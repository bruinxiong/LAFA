"""Holography training and evaluation helpers.
Optimizes DOE parameters to match target fields or intensities across wavelengths.
"""

import sys
import os
import optax
import numpy as np
import orbax.checkpoint as ocp
import wandb
from dataclasses import replace
from functional.propagation import *
from functional import doe 
from functional.loss import batch_scaled_MSE_loss, interference_loss
from utils.metrics import MetricTracker
from utils.setup import sample_prop_cfg
from flax.training.train_state import TrainState
from functools import partial
from tqdm.autonotebook import trange
from scalax.sharding import MeshShardingHelper, FSDPShardingRule
from scalax.utils import JaxRNG
from omegaconf import DictConfig
from jax.experimental.multihost_utils import process_allgather
from utils.distributed import get_rank, get_world_size, logger
from utils.shardings import get_mesh_dims
from utils.plots import crop_center

model_sharding_rule = FSDPShardingRule(fsdp_axis_name='tp')


def optimize_hologram(
    mesh: MeshShardingHelper,
    target,
    prop_cfg: PropagationConfig,
    prop_cfg_eval: PropagationConfig,
    doe_cfg: DictConfig,
    opt_cfg: DictConfig,
    log_cfg: DictConfig,
    params_init,
    evaluate_only=False,
    verbose=False,
):
    """Optimize DOE parameters to produce target field/intensity.

    Args:
        mesh: distributed sharding helper used to annotate JAX computations.
        target: desired output (complex field or intensity array) to match.
        prop_cfg: propagation configuration for training steps.
        prop_cfg_eval: propagation configuration for evaluation/inference.
        doe_cfg: DOE representation and lithography model configuration.
        opt_cfg: optimizer and schedule configuration.
        log_cfg: logging and checkpoint configuration.
        params_init: initial DOE representation parameters.
        evaluate_only: run evaluation without training.
        verbose: enable progress display and extra logs.
    Returns:
        Train loop side-effects; evaluation returns hologram and DOE profile.
    """
    target_type = target.dtype
    dp_zo_dim, dp_wvl_dim, dp_angle_dim, dp_zi_dim, dp_polar_dim, tp_dim = get_mesh_dims(mesh)
    ckpt_options = ocp.CheckpointManagerOptions(max_to_keep=log_cfg.ckpt_max_to_keep, best_fn=lambda metrics: metrics['loss'], best_mode='min')
    # ckpt_options = ocp.CheckpointManagerOptions(max_to_keep=log_cfg.ckpt_max_to_keep)
    mngr = ocp.CheckpointManager(os.path.abspath(log_cfg.ckpt_dir), options=ckpt_options)
    init_step = mngr.latest_step()
    init_step = 0 if init_step is None else init_step

    logger.bind(with_file=True).debug(f'init_step={init_step}')
    
    H = None
    if (opt_cfg.randomize_start_iters > 0):# and not evaluate_only:
        H, input_wave_field, post_correct_field, passband_ratio = propagation_constant_factory(mesh, prop_cfg=prop_cfg, return_values=True)
        logger.bind(with_file=True).debug(f'H: {H.shape} {H.sharding}, input_wave_field: {input_wave_field.shape}, post_correct_field: {post_correct_field.shape}, passband_ratio: {passband_ratio:.2%}')
        incident_energy = (jnp.abs(input_wave_field)**2).sum()
        logger.bind(with_file=True).debug(f'input_wave_field energy: {incident_energy}')
        
    if doe_cfg.upsample_method == 'neural':
        litho_model_and_params = doe.load_litho_model_3d(prop_cfg_eval, doe_cfg, mesh, model_sharding_rule)
        logger.bind(with_file=True).debug(f'Neural lithography model: {litho_model_and_params[0]}')
    else:
        litho_model_and_params = None

    phase_range = doe_cfg.modulation_range_pi * jnp.pi
    forward = doe.generate_single_doe_model(mesh, prop_cfg, doe_cfg, litho_model_and_params=litho_model_and_params)
    forward_eval = doe.generate_single_doe_model(mesh, prop_cfg_eval, doe_cfg, litho_model_and_params=litho_model_and_params)
    
    if opt_cfg.schedule == 'cosine':
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=opt_cfg.lr,
            peak_value=opt_cfg.lr*10,
            warmup_steps=opt_cfg.num_iters // 20,
            decay_steps=opt_cfg.num_iters,
            end_value=opt_cfg.end_lr,
        )
    elif opt_cfg.schedule == 'constant':
        schedule = optax.constant_schedule(opt_cfg.lr)
    else:
        raise NotImplementedError(f'Unknown optimizer schedule: {opt_cfg.schedule}')
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=opt_cfg.weight_decay, nesterov=True)

    @partial(mesh.sjit, out_shardings=model_sharding_rule)
    def init_train_state():
        params = {'repr_params': params_init}
        return TrainState.create(params=params, tx=optimizer, apply_fn=None)
        
    train_state = init_train_state()
    
    if mngr.latest_step():
        train_state = mngr.restore(init_step, args=ocp.args.StandardRestore(train_state))
        logger.bind(with_file=True).debug(f'Restore from checkpoint at {init_step} iterations')
        
    if get_rank() == 0:
        tracker = MetricTracker()

    center_coord = (prop_cfg.shape[-2] // 2, prop_cfg.shape[-1] // 2)
    logger.bind(file_only=True).debug(f'center_coord: {center_coord}')
    
    if target_type in [np.complex64, np.complex128, jnp.complex64, jnp.complex128]:
        # interference_loss_jit = mesh.sjit(interference_loss, in_shardings=(S.pspecs_dp_y, S.pspecs_y_2d), out_shardings=P())
        @partial(mesh.sjit)
        def loss_fn(repr_params, input_wave_field, H, post_correct_field, wvls, wvl_intensity_profile=1):
            loss_dict = {}
            intensity, propagated_field, _ = forward(repr_params, input_wave_field, H, post_correct_field, wvls)
            # energy = ((intensity).mean(axis=(0, 1, 2, 3))).sum()
            # energy_loss = (1 - energy)
            interf_loss = interference_loss(propagated_field, target)
            loss_dict['interf_loss'] = interf_loss
            # loss_dict['energy_loss'] = energy_loss
            loss = loss_dict['interf_loss'] #+ opt_cfg.loss_weight.energy * loss_dict['energy_loss']
            return loss, (loss_dict, intensity, propagated_field)
    elif target_type in [np.float32, np.float64, jnp.float32, jnp.float64]:
        @partial(mesh.sjit)
        def loss_fn(repr_params, input_wave_field, H, post_correct_field, wvls, wvl_intensity_profile=1):
            loss_dict = {}
            intensity, propagated_field, _ = forward(repr_params, input_wave_field, H, post_correct_field, wvls)
            if opt_cfg.target_type == 'array':                
                center_intensity = crop_center(intensity, (prop_cfg.ny_downscaled, prop_cfg.nx_downscaled))
                energy = ((center_intensity).mean(axis=(0, 1, 2, 3)) * target).sum()
            else:
                center_intensity = crop_center(intensity, (prop_cfg.ny_downscaled, prop_cfg.nx_downscaled))
                energy = ((center_intensity).mean(axis=(0, 1, 2, 3))).sum()
            if opt_cfg.wvl.intensity_sum:
                intensity = (intensity * wvl_intensity_profile).sum(axis=1)  # Weighted sum over wavelengths (for partially coherent laser source)
            energy_loss = (1 - energy)
            mse_loss = batch_scaled_MSE_loss(intensity, target)
            loss_dict['mse_loss'] = mse_loss
            loss_dict['energy_loss'] = energy_loss
            # loss_dict['energy'] = (jnp.abs(propagated_field)**2).sum()
            loss = opt_cfg.loss_weight.mse * loss_dict['mse_loss'] + opt_cfg.loss_weight.energy * loss_dict['energy_loss']
            return loss, (loss_dict, intensity, propagated_field)
    else:
        raise NotImplementedError(f'Unknown target type: {target_type}')
    
    @partial(mesh.sjit)
    def train_step(train_state, input_wave_field, H, post_correct_field, wvls, wvl_intensity_profile=1):
        (loss_val, (loss_dict, intensity, propagated_field)), grads = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)(train_state.params, input_wave_field, H, post_correct_field, wvls, wvl_intensity_profile)
        train_state = train_state.apply_gradients(grads=grads)
        return train_state, loss_val, loss_dict, intensity, propagated_field
    
    def evaluate(mesh, prop_cfg_eval, train_state):
        holoimg_np = None
        if get_rank() == 0:
            # eval_shape = prop_cfg_eval.shape_scaled if target_type in [jnp.complex64, jnp.complex128] else prop_cfg_eval.shape
            eval_shape = prop_cfg_eval.shape_downscaled
            holoimg_np = np.zeros(eval_shape, dtype=target_type)
        assert prop_cfg_eval.wvl.shape[1] % dp_wvl_dim == 0
        H_eval = None
        for i in range(prop_cfg_eval.wvl.shape[1] // dp_wvl_dim):
            H_eval, input_wave_field_eval, post_correct_field_eval, passband_ratio = propagation_constant_factory(
                mesh, replace(prop_cfg_eval, wvl=prop_cfg_eval.wvl[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...]), 
                return_values=True, previous_H=H_eval)
            if i == 0 and get_rank() == 0:
                logger.bind(file_only=True).debug(f'H_eval: {H_eval.shape} {H_eval.sharding}, input_wave_field_eval: {input_wave_field_eval.shape} {input_wave_field_eval.sharding}, post_correct_field_eval: {post_correct_field_eval.shape} {post_correct_field_eval.sharding}, passband_ratio: {passband_ratio:.2%}')
            holoimg_i, propagated_field_i, doe_profile = forward_eval(train_state.params, input_wave_field_eval, H_eval, post_correct_field_eval, 
                                   prop_cfg_eval.wvl[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...])
            if target_type in [jnp.complex64, jnp.complex128]:
                holoimg_i = propagated_field_i
            if get_rank() == 0:
                # holoimg_np += process_allgather(holoimg_i) if get_world_size() > 1 else np.array(holoimg_i)
                holoimg_i = process_allgather(holoimg_i) if get_world_size() > 1 else np.array(holoimg_i)
                # holoimg_i = resize_right.resize(holoimg_i, out_shape=(1,1,1,1,1,*eval_shape[-2:]), interp_method=resize_right.interp_methods.box)
                holoimg_np[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...] = holoimg_i
        if get_rank() == 0:
            # holoimg_np /= prop_cfg_eval.wvl.shape[1]
            doe_profile = process_allgather(doe_profile) if get_world_size() > 1 else np.array(doe_profile)
            holoimg_np = holoimg_np.squeeze()
            holoimg_np = holoimg_np[None] if holoimg_np.ndim == 2 else holoimg_np
            
        return holoimg_np, doe_profile
        
    with mesh.mesh:
        if evaluate_only:
            del H, input_wave_field, post_correct_field
            holoimg, doe_profile = evaluate(mesh, prop_cfg_eval, train_state)
            return holoimg, doe_profile
        
        pbar = trange(init_step, opt_cfg.num_iters, initial=init_step, total=opt_cfg.num_iters, dynamic_ncols=True, disable=not verbose, file=sys.stdout)
        
        for cur_iter in pbar:
            if (H is None) or ( (cur_iter >= opt_cfg.randomize_start_iters and (cur_iter) % opt_cfg.randomize_interval == 0) ):
                key = JaxRNG.next_rng()
                logger.bind(file_only=True).debug(f'cur_iter: {cur_iter}, key={key}')
                prop_cfg = sample_prop_cfg(key, prop_cfg, opt_cfg)
                logger.bind(file_only=True).debug(f'wvl={prop_cfg.wvl.squeeze()}')
                logger.bind(file_only=True).debug(f'wvl_intensity_profile={prop_cfg.wvl_intensity_profile.squeeze()}')
                logger.bind(file_only=True).debug(f'zi={prop_cfg.zi.squeeze()}')
                H, input_wave_field, post_correct_field, passband_ratio = propagation_constant_factory(mesh, prop_cfg=prop_cfg, return_values=True)            
                # logger.bind(file_only=True).debug(f'H: {H.shape} {H.sharding}, input_wave_field: {input_wave_field.shape}, post_correct_field: {post_correct_field.shape}, passband_ratio: {passband_ratio:.2%}')
                logger.bind(file_only=True).debug(f'H: {H.shape} {H.sharding} {H.devices()}; passband_ratio: {passband_ratio:.2%}')
                logger.bind(file_only=True).debug(f'input_wave_field: {input_wave_field.shape} {input_wave_field.sharding} {input_wave_field.devices()}')
                logger.bind(file_only=True).debug(f'post_correct_field: {post_correct_field.shape} {post_correct_field.sharding} {post_correct_field.devices()}')                            
            
            train_state, loss_val, loss_dict, intensity, _ = train_step(train_state, input_wave_field, H, post_correct_field, prop_cfg.wvl, prop_cfg.wvl_intensity_profile)
            
            if get_rank() == 0:
                _loss_val = process_allgather(loss_val) if get_world_size() > 1 else loss_val
                _loss_dict = process_allgather(loss_dict) if get_world_size() > 1 else loss_dict
                
                if cur_iter == 0 and get_rank() == 0:
                    logger.bind(file_only=True).debug(f'loss_val: {_loss_val}')
                    logger.bind(file_only=True).debug(f'train_state: {jax.tree.map(lambda x: x.sharding, train_state)}')
                    logger.bind(file_only=True).debug(f'intensity: {intensity.sharding} {intensity.devices()}')
            
            if get_rank() == 0:
                cur_lr = schedule(cur_iter)
                tracker.update("loss", _loss_val)
                for dict_key in _loss_dict:
                    tracker.update(dict_key, _loss_dict[dict_key].item())
                tracker.update("lr", cur_lr)
                summary = tracker.summary(format_str="{:.3e}", instant=True)
                pbar.set_postfix(summary)
                pbar.update()
                
            if (cur_iter % log_cfg.interval == 0 or cur_iter == opt_cfg.num_iters - 1) and get_rank() == 0:
                result = tracker.result(instant=True)
                result.update({"cur_iter": cur_iter})
                summary.update({"cur_iter": cur_iter})
                summary.move_to_end('cur_iter', last=False)
                logger.bind(file_only=True).info(summary)
                if not log_cfg.no_wandb:
                    wandb.log(result)
            
            if cur_iter % log_cfg.ckpt_interval == 0 or cur_iter == opt_cfg.num_iters - 1:
                # if (not log_cfg.no_wandb):
                #     logger.bind(file_only=True).debug(f'Evaluate at {cur_iter} iterations...')
                #     evaluate(mesh, prop_cfg_eval, train_state)

                if get_rank() == 0:
                    logger.bind(file_only=True).debug(f'Checkpoint saved at {cur_iter} iterations')
                
                mngr.save(cur_iter+1, args=ocp.args.StandardSave(train_state), metrics={'loss': loss_val.item()})
                # mngr.save(cur_iter+1, args=ocp.args.StandardSave(train_state))
                mngr.wait_until_finished()

        pbar.close()
        
        del H, input_wave_field, post_correct_field
        # train_state = mngr.restore(mngr.best_step(), args=ocp.args.StandardRestore(train_state))
        holoimg, doe_profile = evaluate(mesh, prop_cfg_eval, train_state)
        
    return holoimg, doe_profile
