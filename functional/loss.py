"""Loss functions for DOE and wavefield optimization using JAX.
All functions expect JAX arrays and return scalars or dictionaries as documented.
"""
import jax.numpy as jnp


def interference_loss(estimate, target):
    """Interference loss between estimated and target complex fields.

    Args:
        estimate (jnp.ndarray): real/complex field, shape `(..., ny, nx)`.
        target (jnp.ndarray): real/complex field, same shape as `estimate`.

    Returns:
        float: scalar `1 - mean(|sum_{y,x} estimate * conj(target)|^2)`.
    """
    # estimate = estimate / estimate.max()
    # target = target / target.max()
    # estimate = jnp.exp(1j * jnp.angle(estimate))
    # target = jnp.exp(1j * jnp.angle(target))
    return 1 - jnp.mean(jnp.abs(jnp.sum(estimate * jnp.conj(target), axis=(-2, -1)))**2)


def batch_scaled_MSE_loss(estimate, target):
    """Batch-scaled MSE with per-sample optimal scaling.

    Args:
        estimate (jnp.ndarray): predicted image, shape `(..., ny, nx)`.
        target (jnp.ndarray): target image, same shape.

    Returns:
        float: scalar mean squared error with optimal per-batch scale.
    """
    eps = jnp.finfo(target.dtype).eps
    estimate = estimate / estimate.max()  # ensure jnp.sum(estimate**2) >> eps
    alpha = jnp.sum(target * estimate, axis=(-2, -1), keepdims=True) / (jnp.sum(estimate**2, axis=(-2, -1), keepdims=True) + eps)
    return jnp.mean((target - alpha * estimate) ** 2)


def scalar_scaled_MSE_loss(estimate, target):
    """Scalar-scaled MSE with a single global optimal scaling.

    Args:
        estimate (jnp.ndarray): predicted image, shape `(..., ny, nx)`.
        target (jnp.ndarray): target image, same shape.

    Returns:
        float: scalar mean squared error with a single optimal scale.
    """
    eps = jnp.finfo(target.dtype).eps
    alpha = jnp.sum(target * estimate) / (jnp.sum(estimate**2) + eps)
    return jnp.mean((target - alpha * estimate) ** 2)


def psf_consistency_loss(intensity, center_coord):
    """Consistency loss combining center energy and channel uniformity.

    Args:
        intensity (jnp.ndarray): PSF intensity, shape `(..., C, ny, nx)`.
        center_coord (Tuple[int, int]): `(y, x)` index of PSF center.

    Returns:
        float: scalar consistency loss.
    """
    eps = jnp.finfo(intensity.dtype).eps
    center_energy = intensity[..., center_coord[0], center_coord[1]]        
    center_energy_mean = center_energy.mean()
    energy_consistency_loss = jnp.mean(jnp.abs(center_energy - center_energy_mean)) / (center_energy_mean + eps)
    
    # Channel consistency loss
    channel_mean = jnp.mean(intensity, axis=1, keepdims=True)
    channel_consistency_loss = jnp.sum(jnp.mean(jnp.abs(intensity - channel_mean), axis=1)) / (channel_mean.sum() + eps)
    return energy_consistency_loss + channel_consistency_loss


def psf_engineer_loss(intensity, target_psf, center_coord):
    """Composite DOE PSF engineering loss.

    Args:
        intensity (jnp.ndarray): PSF intensity, shape `(..., C, ny, nx)`.
        target_psf (jnp.ndarray): target PSF intensity, same shape as `intensity`.
        center_coord (Tuple[int, int]): `(y, x)` center index.

    Returns:
        Dict[str, float]: keys `psf_loss`, `focus_loss`, `cst_loss`, `energy_loss`.
    """
    eps = jnp.finfo(intensity.dtype).eps
    loss_dict = {}
    
    # PSF matching loss
    psf_loss = - jnp.log((intensity * target_psf).sum(axis=(-1, -2)) + eps).mean()
    loss_dict['psf_loss'] = psf_loss
    
    # Center energy maximization loss
    center_energy = intensity[..., center_coord[0], center_coord[1]]
    focus_loss = - jnp.log(center_energy.mean() + eps)
    loss_dict['focus_loss'] = focus_loss
    
    consistency_loss = psf_consistency_loss(intensity, center_coord)
    loss_dict['cst_loss'] = consistency_loss
    
    energy = ((intensity).mean(axis=(0, 1, 2, 3))).sum()
    energy_loss = - jnp.log(energy + eps)
    loss_dict['energy_loss'] = energy_loss
    
    return loss_dict
