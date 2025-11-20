"""Quantization utilities for DOE optimization.
Includes straight-through estimators (STE) for floor and binarization, and
Gumbel-Softmax sampling helpers, implemented with JAX custom VJPs.
"""
import jax
import jax.numpy as jnp
from jax import custom_vjp
from functools import partial


def gumbel_softmax(logits, tau=1.0, axis=-1, key=None):
    """Sample from the Gumbel-Softmax distribution.

    Args:
        logits (jnp.ndarray): unnormalized log-probabilities, shape `(..., K)`.
        tau (float): temperature > 0.
        axis (int): axis along which softmax is computed.
        key (jax.random.PRNGKey): RNG key.

    Returns:
        jnp.ndarray: soft sample with same shape as `logits`.
    """
    gumbels = jax.random.gumbel(key, logits.shape, dtype=logits.dtype)
    gumbels = (logits + gumbels) / tau
    y_soft = jax.nn.softmax(gumbels, axis=axis)
    return y_soft


@partial(custom_vjp)
def floor_ste(x):
    """Straight-through estimator for `floor`.

    Args:
        x (jnp.ndarray): input array.

    Returns:
        jnp.ndarray: `floor(x)` with backward pass `dL/dx = dL/dy`.
    """
    return jnp.floor(x)

def floor_ste_fwd(x):
    return floor_ste(x), x

def floor_ste_bwd(x, g):
    return g,

floor_ste.defvjp(floor_ste_fwd, floor_ste_bwd)  # STE works better than sigmoid


def _divmod(x, y):
    remainder = x % y
    quotient = floor_ste(x / y)
    return remainder, quotient


def quantize2mask(x: jnp.ndarray, anchors: jnp.ndarray, data_range=jnp.pi * 2) -> jnp.ndarray:
    """Generate binary masks indicating quantization bins.

    Args:
        x (jnp.ndarray): input values, shape `(..., ny, nx)`.
        anchors (jnp.ndarray): monotonic thresholds, shape `(L,)` or `(L, 1, 1)`.
        data_range (float): wrap range, defaults to `2*pi`.

    Returns:
        jnp.ndarray: binary masks per anchor, shape `(L, ..., ny, nx)`.
    """
    x = x % data_range
    _, binary_masks = jax.lax.scan(_divmod, x, xs=anchors)
    return binary_masks


def quantize(x: jnp.ndarray, depth_levels: int, data_range=jnp.pi * 2) -> jnp.ndarray:
    """Uniform quantization with STE.

    Args:
        x (jnp.ndarray): input values, shape `(..., ny, nx)`.
        depth_levels (int): number of discrete levels.
        data_range (float): wrap range, defaults to `2*pi`.

    Returns:
        jnp.ndarray: quantized values in `data_range` with `depth_levels` levels.
    """
    x = x % data_range
    step = data_range / depth_levels
    quantized = floor_ste(x / step) * step
    return quantized


@jax.custom_vjp
def binarize_ste(x):
    """Binary STE using `sign` with identity backward.

    Args:
        x (jnp.ndarray): input array.

    Returns:
        jnp.ndarray: `sign(x)`.
    """
    return jnp.sign(x)


def binarize_ste_fwd(x):
    return binarize_ste(x), x


def binarize_ste_bwd(x, g):
    return g,


binarize_ste.defvjp(binarize_ste_fwd, binarize_ste_bwd)


@jax.custom_vjp
def binarize_reste(x, o=1):
    """Binary RESTE with parameter `o` controlling gradient shape.

    Args:
        x (jnp.ndarray): input array.
        o (float): gradient shaping parameter.

    Returns:
        jnp.ndarray: `sign(x)`.
    """
    return jnp.sign(x)


# Define the forward and backward functions
def custom_reste_fwd(x, o):
    return binarize_reste(x, o), (x, o)


def custom_reste_bwd(res, grad_output):
    x, o = res
    interval = 1e-3
    upper_threshold = jnp.pi * 2
    grad_upper = interval ** (1 / o) / interval
    mask1 = ((x <= upper_threshold) & (x > interval)) | (
        (x >= -upper_threshold) & (x < -interval)
    )
    mask2 = (x <= interval) & (x >= -interval)
    tmp = jnp.where(
        mask1,
        (1 / o) * jnp.power(jnp.abs(x), (1 - o) / o),
        jnp.where(mask2, jnp.ones_like(x) * grad_upper, jnp.zeros_like(x)),
    )
    grad_input = tmp * grad_output
    return grad_input, None


# Link them with the custom VJP
binarize_reste.defvjp(custom_reste_fwd, custom_reste_bwd)


def quantize_reste(x, bit_depth, data_range, o=1):
    """RESTE-based uniform quantization via cumulative binary masks.

    Args:
        x (jnp.ndarray): input values, shape `(..., ny, nx)`.
        bit_depth (int): number of bits; levels = `2**bit_depth`.
        data_range (float): wrap range.
        o (float): RESTE gradient shaping parameter.

    Returns:
        jnp.ndarray: quantized values with `2**bit_depth` levels.
    """
    levels = 2**bit_depth
    step = data_range / levels
    stop = data_range - step
    start = step
    anchors = jnp.linspace(
        start, stop, int((stop - start) // step) + 1, endpoint=True, dtype=x.dtype
    )[..., None, None]
    quantized_x = jnp.sum(
        (binarize_reste(x[None] - anchors, o=o) + 1) / 2 * step, axis=0
    )
    return quantized_x
