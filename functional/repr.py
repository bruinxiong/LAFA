"""DOE representation utilities.
Provides profile generators (radial, polynomial, vortex) and helpers to
construct 2D grids and evaluate parameterized profiles.
"""
import jax.numpy as jnp


def get_profile_from_params(repr_params, radial_grid, xx, yy, repr_model='free_1d'):
    """Generate DOE profile from parameters.

    Args:
        repr_params: parameters defining the profile; type depends on `repr_model`.
        radial_grid (jnp.ndarray): normalized radial distances, shape `(N, N)`.
        xx, yy (jnp.ndarray): meshgrid coordinates, shape `(N, N)`.
        repr_model (str): 'free_1d' | 'free_2d' | 'polynomial' | 'edof'.

    Returns:
        jnp.ndarray: DOE profile, shape `(N, N)`.
    """
    dtype = radial_grid.dtype
    if repr_model == 'free_1d':
        doe_profile = create_radially_symmetric_profile(repr_params, radial_grid=radial_grid, dtype=dtype)
    elif repr_model == 'free_2d':
        doe_profile = repr_params
    elif repr_model == 'polynomial':
        doe_profile = create_polynomial_profile(repr_params, radial_grid, dtype=dtype)
    elif repr_model == 'edof':
        doe_profile_radial = create_polynomial_profile(repr_params['radial'], radial_grid, dtype=dtype)
        doe_profile_odd_poly = create_odd_polynomial_profile(repr_params['odd_poly_x'], repr_params['odd_poly_y'], xx, yy, dtype=dtype)
        doe_profile = doe_profile_radial + doe_profile_odd_poly
    else:
        raise NotImplementedError(f"DOE profile model '{repr_model}' is not implemented.")
    return doe_profile


def create_spatial_grid(grid_size, clip=True, dtype=jnp.float32):
    """Create normalized spatial grid and radial distances.

    Args:
        grid_size (int): size for both x and y.
        clip (bool): clip radii to `[0, 1]`.
        dtype (jnp.dtype): dtype for arrays.

    Returns:
        Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: `(radial_distances, xx, yy)` each `(N, N)`.
    """
    x = jnp.linspace(-1, 1, grid_size, dtype=dtype)
    y = jnp.linspace(-1, 1, grid_size, dtype=dtype)
    xx, yy = jnp.meshgrid(x, y)
    radial_distances = jnp.sqrt(xx**2 + yy**2)
    if clip:
        radial_distances = jnp.clip(radial_distances, 0, 1)
    return radial_distances, xx, yy


def horner(x, coeffs):
    """Evaluate polynomial with Horner's method.

    Args:
        x (jnp.ndarray): evaluation points.
        coeffs (jnp.ndarray): coefficients `a_0..a_n`.

    Returns:
        jnp.ndarray: polynomial value with same shape as `x`.
    """
    result = jnp.zeros_like(x)
    for a in reversed(coeffs):
        result = result * x + a
    result = result * x + 0
    return result


def create_odd_polynomial_profile(odd_poly_x, odd_poly_y, xx, yy, dtype=jnp.float32):
    """Create odd-order polynomial profile in x and y.

    Args:
        odd_poly_x (jnp.ndarray): coefficients for x odd powers.
        odd_poly_y (jnp.ndarray): coefficients for y odd powers.
        xx, yy (jnp.ndarray): coordinate grids, shape `(N, N)`.
        dtype (jnp.dtype): dtype for computation.

    Returns:
        jnp.ndarray: profile, shape `(N, N)`.
    """
    result = jnp.zeros_like(xx)
    for i in range(odd_poly_x.shape[0]):
        odd_poly_x_i = odd_poly_x[i]
        odd_poly_y_i = odd_poly_y[i]
        result = result + xx**(2*(i+1)+1) * odd_poly_x_i + yy**(2*(i+1)+1) * odd_poly_y_i
    return result


def create_polynomial_profile(coefficients, radial_grid, dtype=jnp.float32):
    """Create radial polynomial profile using Horner's method.

    Args:
        coefficients (jnp.ndarray): polynomial coefficients.
        radial_grid (jnp.ndarray): normalized radial distances, shape `(N, N)`.
        dtype (jnp.dtype): dtype for computation.

    Returns:
        jnp.ndarray: radial polynomial profile, shape `(N, N)`.
    """
    doe_profile = jnp.zeros_like(radial_grid)
    doe_profile = horner(radial_grid, coefficients)
    return doe_profile


def create_radially_symmetric_profile(phase_vector, radial_grid, dtype=jnp.float32):
    """Create radial profile by linear interpolation over a 1D phase vector.

    Args:
        phase_vector (jnp.ndarray): 1D samples of phase over radius `[0,1]`, shape `(M,)`.
        radial_grid (jnp.ndarray): normalized radial distances, shape `(N, N)`.
        dtype (jnp.dtype): dtype for computation.

    Returns:
        jnp.ndarray: interpolated radial profile, shape `(N, N)`.
    """
    phase_vector = jnp.asarray(phase_vector, dtype=dtype)
    if phase_vector.ndim != 1:
        raise ValueError("phase_vector must be 1-dimensional")
    num_samples = phase_vector.shape[0]
    radial_indices = radial_grid * (num_samples - 1)
    lower_indices = jnp.floor(radial_indices).astype(jnp.int32)
    upper_indices = jnp.minimum(lower_indices + 1, num_samples - 1)
    fractions = radial_indices - lower_indices
    lower_values = phase_vector[lower_indices]
    upper_values = phase_vector[upper_indices]
    return lower_values * (1 - fractions) + upper_values * fractions


def create_vortex_phase(grid_size, charge=1, dtype=jnp.float32):
    """Create vortex phase pattern with given topological charge.

    Args:
        grid_size (int): size for both x and y.
        charge (int): vortex charge (integer).
        dtype (jnp.dtype): dtype.

    Returns:
        jnp.ndarray: phase map `charge * arctan2(y, x)`, shape `(N, N)`.
    """
    x = jnp.linspace(-1, 1, grid_size, dtype=dtype)
    y = jnp.linspace(-1, 1, grid_size, dtype=dtype)
    xx, yy = jnp.meshgrid(x, y)
    angle = jnp.arctan2(yy, xx)
    return charge * angle
