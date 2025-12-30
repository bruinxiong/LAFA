"""PSF and MTF utilities for analysis and visualization.
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy
import matplotlib.pyplot as plt
from jax.scipy.stats import multivariate_normal


def outlier_correct(arr, p=0.01):
    """Clip extremes by percentile to reduce outliers.

    Args:
        arr (jnp.ndarray): input array.
        p (float): lower/upper percentile value.

    Returns:
        jnp.ndarray: clipped array.
    """
    percentile = jnp.percentile(arr, jnp.array([p, 100 - p]))
    arr = jnp.clip(arr, percentile[0], percentile[1])
    return arr


def normalize_psf(psf: jnp.ndarray, clip_percentile=0.01, bandwise=False, axis=(0, 1)):
    """Normalize PSF for visualization with optional bandwise energy normalization.

    Args:
        psf (jnp.ndarray): PSF array.
        clip_percentile (float): percentile for outlier clipping.
        bandwise (bool): normalize per-band by sum along `axis`.
        axis (Tuple[int, int]): axes used for bandwise normalization.

    Returns:
        jnp.ndarray: normalized PSF.
    """
    if bandwise:
        psf = psf / psf.sum(axis=axis, keepdims=True)
    psf = outlier_correct(psf, p=clip_percentile)
    psf = psf / psf.max()
    return psf


def generate_gaussian_psf(psf_size, psf_var, dtype=jnp.float32):
    """Generate Gaussian PSF kernel.

    Args:
        psf_size (int): height/width.
        psf_var (float): variance.
        dtype (jnp.dtype): dtype.

    Returns:
        jnp.ndarray: normalized Gaussian PSF, shape `(psf_size, psf_size)`.
    """

    # Create a grid of coordinates
    x, y = jnp.meshgrid(jnp.arange(psf_size, dtype=dtype), jnp.arange(psf_size, dtype=dtype))
    # Calculate the center position
    center = psf_size // 2
    # Create a Gaussian PSF using multivariate normal distribution
    psf = multivariate_normal.pdf(jnp.dstack((x, y)), mean=jnp.array([center, center], dtype=dtype), cov=psf_var)
    # Normalize the PSF
    psf = psf / jnp.sum(psf)

    return psf


def psf2mtf2d_np(psf):
    """Compute 2D MTF from PSF via FFT.

    Args:
        psf (np.ndarray): PSF array.

    Returns:
        np.ndarray: normalized MTF, same shape as `psf`.
    """
    mtf = np.abs(np.fft.fft2(np.fft.fftshift(psf)))
    mtf = mtf / mtf[..., 0:1, 0:1]
    mtf = np.fft.fftshift(mtf, axes=(-1, -2))
    return mtf


def psf2mtf1d_np(psf, pixel_pitch):
    """Convert PSF to 1D MTF curves along sagittal and tangential axes.

    Args:
        psf (np.ndarray): PSF array.
        pixel_pitch (float): pixel size in meters.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: `(freqs, tangential_mtf, sagittal_mtf)`.
    """
    ny, nx = psf.shape[-2:]

    # Extract 1D PSFs along the sagittal and tangential directions
    center_y, center_x = ny // 2, nx // 2
    sagittal_psf = psf[..., center_y, :]
    tangential_psf = psf[..., :, center_x]

    # Fourier Transform to get the MTFs
    sagittal_mtf = np.abs(np.fft.fft(sagittal_psf))
    tangential_mtf = np.abs(np.fft.fft(tangential_psf))
    
    num_pixels_per_mm = 1e-3 / pixel_pitch
    # Create frequency axis in line pair/mm
    freqs = np.fft.fftfreq(ny, d=1 / num_pixels_per_mm)
    nonneg_mask = freqs >= 0

    sagittal_mtf = sagittal_mtf[..., nonneg_mask]
    tangential_mtf = tangential_mtf[..., nonneg_mask]
    
    # Normalize the MTFs
    sagittal_mtf /= sagittal_mtf.max(axis=-1, keepdims=True)
    tangential_mtf /= tangential_mtf.max(axis=-1, keepdims=True)

    return freqs[nonneg_mask], tangential_mtf, sagittal_mtf


def jinc_np(r):
    """Jinc function `J1(r)/r` with value 0.5 at r=0.

    Args:
        r (np.ndarray): radial distances.

    Returns:
        np.ndarray: jinc values.
    """
    mask = (r < 1e-8) & (r > -1e-8)
    eps = np.finfo(r.dtype).eps
    out = scipy.special.j1(r) / (r + eps)
    out = np.where(mask, 0.5, out)
    return out


def airydisk_np(x_coord, y_coord, f_number, wavelength, dtype=np.float32):
    """Compute Airy disk PSF over a 2D grid.

    Args:
        x_coord (np.ndarray): x coordinates.
        y_coord (np.ndarray): y coordinates.
        f_number (float): F-number.
        wavelength (float): wavelength in meters.
        dtype (np.dtype): dtype.

    Returns:
        np.ndarray: normalized Airy PSF, shape like `x_coord`/`y_coord`.
    """
    rr = np.sqrt(x_coord**2 + y_coord**2)
    u_eff = rr * np.pi / wavelength / f_number
    psf = (2 * jinc_np(u_eff)) ** 2
    psf = psf / psf.sum(axis=(-1, -2), keepdims=True)
    return psf


def airydisk_ft_np(Fr, f_number, wavelength):
    """Fourier transform of the Airy disk (OTF for circular aperture).

    Args:
        Fr (np.ndarray): radial spatial frequency.
        f_number (float): F-number.
        wavelength (float): wavelength in meters.

    Returns:
        np.ndarray: OTF values with same shape as `Fr`.
    """
    extinction = 1 / (wavelength * f_number)
    s = np.abs(Fr) / extinction
    s[s > 1] = 1
    return (2 / np.pi) * (np.arccos(s) - s * np.sqrt(1 - s ** 2))


def encircled_energy(psf, x_coord, y_coord, radii):
    """Compute encircled energy within given radii.

    Args:
        psf (np.ndarray): PSF array, shape `(C, H, W)`.
        x_coord (np.ndarray): x coordinates, shape `(1, W)`.
        y_coord (np.ndarray): y coordinates, shape `(H, 1)`.
        radii (np.ndarray): radii.

    Returns:
        np.ndarray: encircled energy per radius, shape `(C, R)`.
    """
    distances = np.sqrt(x_coord*x_coord + y_coord*y_coord)
    # Calculate encircled energy for each radius
    ee = np.stack([
        np.sum(psf * (distances <= r), axis=(-1, -2))
        for r in radii
    ], axis=1)
    
    return ee


def diffraction_limited_encircled_energy(f_number, wavelength, radii):
    """Analytical encircled energy for diffraction-limited circular aperture.

    Args:
        f_number (float): F-number.
        wavelength (float): wavelength in meters.
        radii (np.ndarray): radii.

    Returns:
        np.ndarray: encircled energy values.
    """
    p = radii * np.pi / f_number / wavelength
    return 1 - scipy.special.j0(p)**2 - scipy.special.j1(p)**2
