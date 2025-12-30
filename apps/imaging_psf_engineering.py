"""Imaging PSF engineering utilities.
Trains DOE parameters to shape PSF across wavelengths and angles; logs EE/MTF metrics.
"""

import sys
import os
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import wandb
import matplotlib.pyplot as plt
from os.path import join
from omegaconf import DictConfig
from dataclasses import replace
from functools import partial
from flax.training.train_state import TrainState
from functional import doe
from functional.loss import psf_engineer_loss, batch_scaled_MSE_loss, psf_consistency_loss, scalar_scaled_MSE_loss
from functional.propagation import PropagationConfig, propagation_constant_factory, propagation_function_factory
from scalax.sharding import MeshShardingHelper, FSDPShardingRule, PartitionSpec as P
from scalax.utils import JaxRNG
from tqdm.autonotebook import trange
from jax.experimental.multihost_utils import process_allgather
from utils.distributed import get_rank, get_world_size, logger
from utils.psf import psf2mtf1d_np, psf2mtf2d_np, generate_gaussian_psf, airydisk_np, encircled_energy
from utils.plots import inspect_line_profile
from utils.metrics import MetricTracker
from utils.shardings import get_mesh_dims
from utils.setup import sample_prop_cfg

model_sharding_rule = FSDPShardingRule(fsdp_axis_name='tp')


def invariant_psf_engineering_randomized(
    mesh: MeshShardingHelper,
    prop_cfg: PropagationConfig,
    prop_cfg_eval: PropagationConfig,
    doe_cfg: DictConfig,
    opt_cfg: DictConfig,
    log_cfg: DictConfig,
    doe_init=None,
    evaluate_only=False,
    verbose=True,
):
    """Randomized training loop for invariant PSF engineering with logging.

    Args:
        mesh: distributed sharding helper.
        prop_cfg: training propagation config.
        prop_cfg_eval: evaluation propagation config.
        doe_cfg: DOE representation and lithography config.
        opt_cfg: optimization/schedule config.
        log_cfg: logging/checkpoint config.
        doe_init: initial DOE representation parameters.
        evaluate_only: run evaluation without training.
        verbose: enable progress display.
    Returns:
        psf_eval_np, doe_profile when evaluate_only; otherwise training side-effects.
    """
    dtype = prop_cfg.dtype
    dp_zo_dim, dp_wvl_dim, dp_angle_dim, dp_zi_dim, dp_polar_dim, tp_dim = get_mesh_dims(mesh)

    os.makedirs(log_cfg.ckpt_dir, exist_ok=True)
    ckpt_options = ocp.CheckpointManagerOptions(max_to_keep=log_cfg.ckpt_max_to_keep)
    mngr = ocp.CheckpointManager(os.path.abspath(log_cfg.ckpt_dir), options=ckpt_options)
    init_step = mngr.latest_step()
    init_step = 0 if init_step is None else init_step

    logger.bind(file_only=True).debug(f'init_step={init_step}')
    
    H = None
    # H must be initialized first before invoking ocp mngr restore otherwise it will trigger a bug 
    # (aborting: fork() is not allowed since tensorstore uses internal threading)
    if (opt_cfg.randomize_start_iters > 0):
        if len(prop_cfg.wvl) != opt_cfg.wvl.num_samples:
            key = JaxRNG.next_rng()
            prop_cfg_train = sample_prop_cfg(key, prop_cfg, opt_cfg, fixed_wvls=None)
            theta = jax.random.normal(key+222, shape=(opt_cfg.theta.num_samples,), dtype=dtype) * opt_cfg.theta.std
            # zo_inv = jax.random.uniform(key+333, shape=(opt_cfg.zo.num_samples,), minval=1e-2, maxval=2, dtype=dtype)
            # zo = 1 / zo_inv
            # prop_cfg_train = replace(prop_cfg_train, theta=theta, zo=zo)
            prop_cfg_train = replace(prop_cfg_train, theta=theta)
            
            logger.bind(file_only=True).debug(f'wvl: {prop_cfg_train.wvl.squeeze()}')
            logger.bind(file_only=True).debug(f'theta: {prop_cfg_train.theta.squeeze() * 180 / np.pi}')
            # logger.bind(file_only=True).debug(f'zo: {prop_cfg_train.zo.squeeze()}')
            H, input_wave_field, post_correct_field, passband_ratio = propagation_constant_factory(mesh, prop_cfg_train, return_values=True, previous_H=H)
        else:
            H, input_wave_field, post_correct_field, passband_ratio = propagation_constant_factory(mesh, prop_cfg=prop_cfg, return_values=True)
        
        logger.bind(with_file=True).debug(f'H: {H.shape} {H.sharding}, input_wave_field: {input_wave_field.shape} {input_wave_field.sharding}, post_correct_field: {post_correct_field.shape} {post_correct_field.sharding}, passband_ratio: {passband_ratio:.2%}')
    
    @partial(mesh.sjit, out_shardings=P())
    def init_target_psf():
        target_psf = generate_gaussian_psf(prop_cfg.shape_downscaled[-2], opt_cfg.target_psf_std**2, dtype=dtype)
        target_psf = target_psf / target_psf.max()
        return target_psf
    
    ny_eval, nx_eval = prop_cfg_eval.shape[-2:]
    x_coord = np.linspace(-1, 1, nx_eval, dtype=dtype).reshape(1, -1) * (nx_eval * prop_cfg_eval.dx  / 2)
    y_coord = np.linspace(-1, 1, ny_eval, dtype=dtype).reshape(-1, 1) * (ny_eval * prop_cfg_eval.dy  / 2)
    radii = np.linspace(0, (ny_eval * prop_cfg_eval.dy  / 2), 100)
    
    # target_psf = airydisk_np(prop_cfg.nx, prop_cfg.ny, prop_cfg.dx, prop_cfg.dy, prop_cfg.f_number, prop_cfg.wvl)
    # target_psf = init_target_psf(target_psf)
    target_psf = init_target_psf()
    logger.bind(file_only=True).debug(f'target_psf: {target_psf.shape} {target_psf.sharding} {target_psf.devices()}')

    # x = np.arange(target_psf.shape[-1])
    # fig = inspect_line_profile(x, target_psf[:, target_psf.shape[-1]//2][None], f'Target PSF', labels=[f'std={opt_cfg.target_psf_std}'])
    # fig.write_image(join(log_cfg.ckpt_dir, f"target_psf.pdf"))

    if opt_cfg.schedule == 'cosine':
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=opt_cfg.lr,
            peak_value=opt_cfg.lr,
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
        params = {'repr_params': doe_init}
        return TrainState.create(params=params, tx=optimizer, apply_fn=None)
    
    train_state = init_train_state()
    # restore_args = orbax_utils.restore_args_from_target(train_state)
    # mngr.restore(init_step, items=train_state, restore_kwargs={'restore_args': restore_args})
    if mngr.latest_step():
        train_state = mngr.restore(init_step, args=ocp.args.StandardRestore(train_state))
        logger.bind(with_file=True).debug(f'Restore from checkpoint at {init_step} iterations')
        
    if get_rank() == 0:
        tracker = MetricTracker()
    
    litho_model_and_params = None
    if doe_cfg.upsample_method == 'neural':
        litho_model_and_params = doe.load_litho_model_3d(prop_cfg_eval, doe_cfg, mesh, model_sharding_rule)
        logger.bind(with_file=True).debug(f'Neural lithography model: {litho_model_and_params[0]}')
    else:
        litho_model_and_params = None

    forward = doe.generate_single_doe_model(mesh, prop_cfg=prop_cfg_eval, doe_cfg=doe_cfg, litho_model_and_params=litho_model_and_params)
    
    center_coord = (prop_cfg.shape[-2] // 2, prop_cfg.shape[-1] // 2)
    logger.bind(file_only=True).debug(f'center_coord: {center_coord}')

    @partial(mesh.sjit, out_shardings=(P(), (None, None)), )
    def loss_fn(params, input_wave_field, H, post_correct_field, wvls):
        intensity, _, _ = forward(params, input_wave_field, H, post_correct_field, wvls) #quantize_aware=True)
        loss_dict = psf_engineer_loss(intensity, target_psf, center_coord)
        loss = opt_cfg.loss_weight.psf * loss_dict['psf_loss'] + \
            opt_cfg.loss_weight.consistency * loss_dict['cst_loss'] + \
                opt_cfg.loss_weight.focus * loss_dict['focus_loss'] + \
                opt_cfg.loss_weight.energy * loss_dict['energy_loss']
        
        return loss, (loss_dict, intensity)

    @partial(mesh.sjit)
    def train_step(train_state, input_wave_field, H, post_correct_field, wvls):
        (loss_val, (loss_dict, psf_train)), grads = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)(train_state.params, input_wave_field, H, post_correct_field, wvls)
        train_state = train_state.apply_gradients(grads=grads)
        return train_state, loss_val, loss_dict, psf_train
    
    def evaluate(mesh, prop_cfg_eval, train_state):
        psf_eval_np = None
        # if evaluate_only and os.path.exists(join(log_cfg.ckpt_dir, 'psf_eval.npy')) and get_rank() == 0:
        #     logger.bind(with_file=True).debug(f'Skip PSF compute --- load PSF from {join(log_cfg.ckpt_dir, "psf_eval.npy")}')
        #     psf_eval_np = np.load(join(log_cfg.ckpt_dir, 'psf_eval.npy'))
        # else:
        if get_rank() == 0:
            psf_eval_np = np.zeros(prop_cfg_eval.shape, dtype=prop_cfg_eval.dtype)
        
        assert prop_cfg_eval.wvl.shape[1] % dp_wvl_dim == 0
        for i in range(prop_cfg_eval.wvl.shape[1] // dp_wvl_dim):
            H_eval, input_wave_field_eval, post_correct_field_eval, passband_ratio = propagation_constant_factory(
                mesh, replace(prop_cfg_eval, wvl=prop_cfg_eval.wvl[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...]), 
                return_values=True)
            if i <= 1:
                logger.bind(file_only=True).debug(f'H_eval: {H_eval.shape} {H_eval.sharding} {H_eval.devices()}; passband_ratio: {passband_ratio:.2%}')
                logger.bind(file_only=True).debug(f'input_wave_field_eval: {input_wave_field_eval.shape} {input_wave_field_eval.sharding} {input_wave_field_eval.devices()}')
                logger.bind(file_only=True).debug(f'post_correct_field_eval: {post_correct_field_eval.shape} {post_correct_field_eval.sharding} {post_correct_field_eval.devices()}')
            psf_eval_i, _, doe_profile = forward(train_state.params, input_wave_field_eval, H_eval, post_correct_field_eval, prop_cfg_eval.wvl[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...])
            if get_rank() == 0:
                psf_eval_i = process_allgather(psf_eval_i) if get_world_size() > 1 else np.array(psf_eval_i)
                if i % 5 == 0:
                    logger.bind(file_only=True).debug(f'i: {i}; psf_eval_np: {psf_eval_np.shape} {psf_eval_np.dtype}; psf_eval_i: {psf_eval_i.shape} {psf_eval_i.dtype}')
                psf_eval_np[:, i*dp_wvl_dim:(i+1)*dp_wvl_dim, ...] = psf_eval_i
        
        # H_eval, input_wave_field_eval, post_correct_field_eval, _ = propagation_constant_factory(
        #     mesh, replace(prop_cfg_eval, wvl=prop_cfg_eval.wvl), 
        #     return_values=True)
        # psf_eval, _, _ = forward(train_state.params, input_wave_field_eval, H_eval, post_correct_field_eval, prop_cfg_eval.wvl)
        # if get_rank() == 0:
        #     psf_eval = process_allgather(psf_eval) if get_world_size() > 1 else np.array(psf_eval)
        #     logger.bind(file_only=True).debug(f'psf_eval_np: {psf_eval_np.shape}; psf_eval: {psf_eval.shape}')
        #     psf_eval_np = psf_eval
        
        if get_rank() == 0:
            # mtf = psf2mtf2d_np(psf_eval_np[0, 0, 0, :, :])[:, prop_cfg_eval.nx // 2]
            # mtf_ = np.fft.fftshift(np.abs(np.fft.fft(psf_eval_np[0, 0, 0, :, :].sum(axis=0))))
            # mtf_ = mtf_ / mtf_.max()
            # plt.plot(np.arange(len(mtf)), mtf)
            # plt.plot(np.arange(len(mtf_)), mtf_, 'o')
            # plt.show()
            
            doe_profile = process_allgather(doe_profile) if get_world_size() > 1 else np.array(doe_profile)

            wvl_labels = [f"{wvl*1e9:.2f} nm" for wvl in prop_cfg_eval.wvl.squeeze()] if prop_cfg_eval.shape[1] > 1 else [f"{prop_cfg_eval.wvl.item()*1e9:.2f} nm"]
            theta_labels = [f"{theta*180/np.pi:.1f} deg" for theta in prop_cfg_eval.theta.squeeze()] if prop_cfg_eval.shape[2] > 1 else [f"{prop_cfg_eval.theta.item()*180/np.pi:.1f} deg"]
            
            for k, theta_label in enumerate(theta_labels):
                psf_eval_np_ = psf_eval_np[..., k, 0, 0, :, :].squeeze()
                psf_eval_np_ = psf_eval_np_[None] if psf_eval_np_.ndim == 2 else psf_eval_np_
                
                ee = encircled_energy(psf_eval_np_, x_coord, y_coord, radii)
                auc_ee = np.trapz(ee, dx=1/len(radii), axis=-1).mean()
                
                logger.bind(file_only=True).debug(f'Normalized area under encircled energy curve: {auc_ee:.2%}')
                
                fig = inspect_line_profile(radii / 1e-6, ee, f'Encircled Energy (theta={theta_label})', wvl_labels, xaxis_title='Spot Radius (um)', yaxis_title='Focusing efficiency')
                fig.write_image(join(log_cfg.ckpt_dir, f"encircled_energy_theta_{theta_label}.pdf"))
                logger.bind(file_only=True).debug(f'Save encircled energy to {join(log_cfg.ckpt_dir, f"encircled_energy_theta_{theta_label}.pdf")}')
                
                if not log_cfg.no_wandb:
                    wandb.log({f"Encircled Energy (Eval) (theta={theta_label})": fig})
                
                # psf_eval_np_1d = crop_center(psf_eval_np_, (100, 100))[..., 50]
                # x = np.arange(100)
                psf_eval_np_1d = psf_eval_np_[..., psf_eval_np.shape[-1]//2]
                x = np.arange(psf_eval_np.shape[-1])
                fig = inspect_line_profile(x, psf_eval_np_1d, f'PSF Profile (theta={theta_label})', wvl_labels)
                fig.write_image(join(log_cfg.ckpt_dir, f"psf_profile_theta_{theta_label}.pdf"))
                logger.bind(file_only=True).debug(f'Save PSF profile to {join(log_cfg.ckpt_dir, f"psf_profile_theta_{theta_label}.pdf")}')
                
                if not log_cfg.no_wandb:
                    wandb.log({f"PSF Profile (Eval) (theta={theta_label})": fig})

                # psf_eval_np_cropped = crop_center(psf_eval_np_, (5000, 5000))
                psf_eval_np_cropped = psf_eval_np_
                mtf_freq, mtf_tangential, mtf_sagittal = psf2mtf1d_np(psf_eval_np_cropped, prop_cfg_eval.dx)
                fig = inspect_line_profile(mtf_freq, mtf_tangential, f'MTF (theta={theta_label})', wvl_labels, xaxis_title='Spatial Frequency (cycles/mm)', yaxis_title='MTF')
                fig.write_image(join(log_cfg.ckpt_dir, f"mtf_tangential_theta_{theta_label}.pdf"))
                logger.bind(file_only=True).debug(f'Save MTF tangential to {join(log_cfg.ckpt_dir, f"mtf_tangential_theta_{theta_label}.pdf")}')
                if not log_cfg.no_wandb:
                    wandb.log({f"MTF tangential (Eval) (theta={theta_label})": fig})
                
                fig = inspect_line_profile(mtf_freq, mtf_sagittal, f'MTF (theta={theta_label})', wvl_labels, xaxis_title='Spatial Frequency (cycles/mm)', yaxis_title='MTF')
                fig.write_image(join(log_cfg.ckpt_dir, f"mtf_sagittal_theta_{theta_label}.pdf"))
                logger.bind(file_only=True).debug(f'Save MTF sagittal to {join(log_cfg.ckpt_dir, f"mtf_sagittal_theta_{theta_label}.pdf")}')
                if not log_cfg.no_wandb:
                    wandb.log({f"MTF sagittal (Eval) (theta={theta_label})": fig})
                
        return psf_eval_np, doe_profile
    
    with mesh.mesh:
        if evaluate_only:
            del H # input_wave_field, post_correct_field
            return evaluate(mesh, prop_cfg_eval, train_state)
    
        pbar = trange(init_step, opt_cfg.num_iters, initial=init_step, total=opt_cfg.num_iters, dynamic_ncols=True, disable=not verbose, file=sys.stdout)
        # fixed_wvls = jnp.array([doe_cfg.wvl_nominal], dtype=dtype)
        for cur_iter in pbar:
            if H is None or ( (cur_iter >= opt_cfg.randomize_start_iters and (cur_iter) % opt_cfg.randomize_interval == 0) ):
                key = JaxRNG.next_rng()
                logger.bind(file_only=True).debug(f'cur_iter={cur_iter}: key={key}')
                prop_cfg_train = sample_prop_cfg(key, prop_cfg, opt_cfg, fixed_wvls=None)
                
                theta = jax.random.normal(key+222, shape=(opt_cfg.theta.num_samples,), dtype=dtype) * opt_cfg.theta.std                
                # zo_inv = jax.random.uniform(key+333, shape=(opt_cfg.zo.num_samples,), minval=1e-2, maxval=2, dtype=dtype)
                # zo = 1 / zo_inv
                
                # prop_cfg_train = replace(prop_cfg_train, theta=theta, zo=zo)
                prop_cfg_train = replace(prop_cfg_train, theta=theta)
                
                H, input_wave_field, post_correct_field, _ = propagation_constant_factory(mesh, prop_cfg_train, return_values=True, previous_H=H)
                
                logger.bind(file_only=True).debug(f'wvl: {prop_cfg_train.wvl.squeeze()}')
                logger.bind(file_only=True).debug(f'theta: {prop_cfg_train.theta.squeeze() * 180 / np.pi}')
                # logger.bind(file_only=True).debug(f'zo: {prop_cfg_train.zo.squeeze()}')
                # logger.bind(file_only=True).debug(f'train_state.params: {train_state.params['repr_params'].shape} {train_state.params['repr_params'][:32]}')
                logger.bind(file_only=True).debug(f'train_state.params: {train_state.params['repr_params']}')
                
                if cur_iter == 0:
                    logger.bind(file_only=True).debug(f'H: {H.shape} {H.sharding} {H.devices()}')
                    logger.bind(file_only=True).debug(f'input_wave_field: {input_wave_field.shape} {input_wave_field.sharding} {input_wave_field.devices()}')
                    logger.bind(file_only=True).debug(f'incident energy: {jnp.sum(jnp.abs(input_wave_field)**2)}')
                    # if get_rank() == 0:
                    #     logger.bind(file_only=True).debug(jax.jit(loss_fn).lower(train_state.params, input_wave_field, H).compile().as_text())
                    loss_val = loss_fn(train_state.params, input_wave_field, H, post_correct_field, prop_cfg_train.wvl)[0]
                    logger.bind(file_only=True).debug(f'loss_val: {loss_val.sharding} {loss_val.devices()} {loss_val.shape} {loss_val.dtype}')
            
            train_state, loss_val, loss_dict, psf_train = train_step(train_state, input_wave_field, H, post_correct_field, prop_cfg_train.wvl)

            if get_world_size() > 1 and get_rank() == 0:
                loss_val = process_allgather(loss_val)
                loss_dict = process_allgather(loss_dict)

                if cur_iter == 0 and get_rank() == 0:
                    logger.bind(file_only=True).debug(f'loss_val: {loss_val}')
                    logger.bind(file_only=True).debug(f'train_state: {jax.tree.map(lambda x: x.sharding, train_state)}')
                    logger.bind(file_only=True).debug(f'psf_spectrum: {psf_train.sharding} {psf_train.devices()}')
            
            # if get_rank() == 0: import ipdb; ipdb.set_trace()
            # sync_global_devices('stop')
            
            if get_rank() == 0:
                cur_lr = schedule(cur_iter)
                tracker.update("loss", loss_val.item())
                for dict_key in loss_dict:
                    tracker.update(dict_key, loss_dict[dict_key].item())
                tracker.update("lr", cur_lr)
                summary = tracker.summary(format_str="{:.2e}", instant=True)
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
                if get_rank() == 0:
                    logger.bind(file_only=True).debug(f'Checkpoint saved at {cur_iter} iterations')
                    
                mngr.save(cur_iter+1, args=ocp.args.StandardSave(train_state))
                mngr.wait_until_finished()
                
                if cur_iter == opt_cfg.num_iters - 1:
                    logger.bind(file_only=True).debug(f'Evaluate at {cur_iter} iterations...')
                    del H, input_wave_field, post_correct_field
                    psf_eval_np, doe_profile = evaluate(mesh, prop_cfg_eval, train_state)

        pbar.close()

    return psf_eval_np, doe_profile
