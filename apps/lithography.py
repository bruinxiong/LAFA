"""Neural lithography model fitting utilities.
Provides training loop to fit a 3D kernel model from design/measurement pairs.
"""

import sys
import os
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import jax_dataloader as jdl
from skimage.metrics import normalized_root_mse
from networks.neural_litho import D2FNet3D
from tqdm.autonotebook import trange
from utils.metrics import MetricTracker, peak_signal_noise_ratio
from utils.distributed import logger
from utils.data import ArrayDictDataset
from omegaconf import DictConfig


def fit_neural_litho_kernel_3d(
    designs,
    measurements,
    model_cfg: DictConfig,
    opt_cfg: DictConfig,
    log_cfg: DictConfig,
    verbose=False,
):
    """Fit a 3D neural lithography kernel.

    Args:
        designs: input design arrays.
        measurements: measured outputs aligned to designs.
        model_cfg: model configuration.
        opt_cfg: optimizer/schedule configuration.
        log_cfg: logging/checkpoint configuration.
        verbose: show progress bar.
    Returns:
        model, params: trained model and parameters.
    """
    ckpt_options = ocp.CheckpointManagerOptions(max_to_keep=log_cfg.ckpt_max_to_keep)
    mngr = ocp.CheckpointManager(os.path.abspath(log_cfg.ckpt_dir), options=ckpt_options)
    init_step = mngr.latest_step()
    init_step = 0 if init_step is None else init_step    
    logger.bind(with_file=True).debug(f'init_step={init_step}')
    
    scale_factor = model_cfg.scale_factor
    logger.bind(with_file=True).debug(f'design: {designs.shape} {type(designs)}, measurements: {measurements.shape} {type(measurements)}')

    inputs = np.array(designs[..., None], dtype=np.float32)
    targets = np.array(measurements[..., None], dtype=np.float32)
    
    dataset = ArrayDictDataset({'inp': inputs, 'target': targets}, rand_aug=opt_cfg.data_aug, axes=(-3, -2))
    data_loader = jdl.DataLoader(dataset, backend='jax', batch_size=opt_cfg.batch_size, shuffle=True)

    model = D2FNet3D(features=model_cfg.features, kernel_sizes=model_cfg.kernel_sizes, upsample_ratio=scale_factor)
    # model = MTFModel(upsample_ratio=scale_factor, kernel_size=7)
    logger.bind(with_file=True).debug(f'Neural lithography model: {model}')
    params = model.init(jax.random.key(0), jnp.ones((1, 24, 24, 1)))  # Initialization call
    
    if mngr.latest_step():
        params = mngr.restore(init_step, args=ocp.args.StandardRestore(params))
        logger.bind(with_file=True).debug(f'Restore from checkpoint at {init_step} iterations')        

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=opt_cfg.lr,
        peak_value=opt_cfg.lr*10,
        warmup_steps=opt_cfg.num_iters // 20,
        decay_steps=opt_cfg.num_iters,
        end_value=opt_cfg.end_lr,
    )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=opt_cfg.weight_decay, nesterov=True)    
    opt_state = optimizer.init(params)
    
    @jax.jit
    def loss_fn(params, inp, target):
        pred = model.apply(params, inp)
        # loss = jnp.mean((pred - target) ** 2)
        loss = jnp.mean(jnp.abs(pred - target))
        return loss

    # Update function
    @jax.jit
    def update(params, opt_state, data):
        loss_val, grads = jax.value_and_grad(loss_fn, argnums=0)(params, data['inp'], data['target'])
        updates, opt_state = optimizer.update(grads, opt_state, params=params)
        new_weights = optax.apply_updates(params, updates)
        return new_weights, opt_state, loss_val

    # pbar = trange(opt_cfg.num_iters, dynamic_ncols=True, disable=not verbose, file=sys.stdout)
    pbar = trange(init_step, opt_cfg.num_iters, initial=init_step, total=opt_cfg.num_iters, dynamic_ncols=True, disable=not verbose, file=sys.stdout)
    
    tracker = MetricTracker()

    data_iterator = iter(data_loader)
    for cur_iter in pbar:
        try:
            data = next(data_iterator)
        except StopIteration:
            data_iterator = iter(data_loader)
            data = next(data_iterator)
        
        if cur_iter == init_step:
            logger.bind(with_file=True).debug(f'inp: {data["inp"].shape} {type(data['inp'])}, target: {data["target"].shape} {type(data["target"])}')
            
        params, opt_state, loss_val = update(params, opt_state, data)
        
        cur_lr = schedule(cur_iter)
        tracker.update('loss', loss_val)
        tracker.update('lr', cur_lr)
        summary = tracker.summary(format_str="{:.3e}", instant=True)
        pbar.set_postfix(summary)
        pbar.update()
    
        if (cur_iter % log_cfg.interval == 0 or cur_iter == opt_cfg.num_iters - 1):
            summary.update({"cur_iter": cur_iter})
            summary.move_to_end('cur_iter', last=False)
            logger.bind(file_only=True).info(summary)

    pbar.close()

    preds = model.apply(params, inputs)[..., 0] # type: ignore
    preds = preds - preds.mean() + targets.mean()
    res_psnr = peak_signal_noise_ratio(targets[..., 0], preds)
    nrmse = normalized_root_mse(targets[..., 0], preds)
    
    logger.bind(with_file=True).debug(f'PSNR (Train): {res_psnr.mean():.3f} dB')
    logger.bind(with_file=True).debug(f'NRMSE (Train): {nrmse:.4f}')
    
    # checkpointer.save(join(os.path.abspath(log_cfg.ckpt_dir), 'd2fnet3d'), params)
    mngr.save(cur_iter, args=ocp.args.StandardSave(params))
    mngr.wait_until_finished()
    
    # return preds, targets.squeeze(), res_psnr
    return model, params
