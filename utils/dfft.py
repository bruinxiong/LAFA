"""Distributed FFT utilities for JAX with custom partitioning.
Provides partition-aware `fft2`/`ifft2` factories and VJP wrappers.
"""
import jax
from typing import Callable
from functools import partial
from jax import numpy as jnp
from jax.experimental.custom_partitioning import custom_partitioning
from jax.sharding import PartitionSpec as P, NamedSharding


def fft_partitioner(fft_func: Callable[[jax.Array], jax.Array], partition_spec: P):    
    """Wrap an FFT function with custom partitioning and sharding inference.

    Args:
        fft_func (Callable): FFT function of signature `(x) -> y`.
        partition_spec (P): desired `PartitionSpec` for outputs.

    Returns:
        Callable: function with custom partitioning metadata.
    """
    @partial(custom_partitioning)
    def func(x):                
        return fft_func(x)

    def supported_sharding(mesh):
        return NamedSharding(mesh, partition_spec)

    def partition(mesh, arg_shapes, result_shape):
        result_sharding = supported_sharding(mesh)
        arg_shardings = (result_sharding, )
        return mesh, fft_func, result_sharding, arg_shardings

    def infer_sharding_from_operands(mesh, arg_shapes, shape):
        return supported_sharding(mesh)

    func.def_partition(
        infer_sharding_from_operands=infer_sharding_from_operands,
        partition=partition
    )

    return func


def fft_custom_vjp(fft_func, ifft_func):
    """Create custom VJP wrappers for distributed FFT/IFFT functions.

    Args:
        fft_func (Callable): forward FFT.
        ifft_func (Callable): inverse FFT.

    Returns:
        Tuple[Callable, Callable]: `(fft_wrapper, ifft_wrapper)` with custom VJPs.
    """
    @partial(jax.custom_vjp)
    def fft_wrapper(x):
        return fft_func(x)
    
    @partial(jax.custom_vjp)
    def ifft_wrapper(x):
        return ifft_func(x)
    
    def fft_fwd(x):
        return fft_func(x), None

    def fft_bwd(ctx, g):
        return (fft_func(g), )
    
    def ifft_fwd(x):
        return ifft_func(x), None

    def ifft_bwd(ctx, g):
        return (ifft_func(g), )

    fft_wrapper.defvjp(fft_fwd, fft_bwd)
    ifft_wrapper.defvjp(ifft_fwd, ifft_bwd)
    
    return fft_wrapper, ifft_wrapper


def dfft_factory(
    yshard_specs_fft: P,
    xshard_specs_fft: P,
    xshard_specs_ifft: P,
    yshard_specs_ifft: P,
    basis_2d: bool = False,
):
    """Factory for distributed 2D FFT/IFFT with sharding specs.

    Args:
        yshard_specs_fft (P): sharding for output of first FFT.
        xshard_specs_fft (P): sharding for output of second FFT.
        xshard_specs_ifft (P): sharding for input to IFFT second axis.
        yshard_specs_ifft (P): sharding for input to IFFT first axis.
        basis_2d (bool): use built-in 2D basis functions when True.

    Returns:
        Tuple[Callable, Callable]: `(D_fft2d, D_ifft2d)` partition-aware distributed (i)FFT functions.
    """
    if not basis_2d:
        fft_X = fft_partitioner(partial(jnp.fft.fft, axis=-1), yshard_specs_fft)
        ifft_X = fft_partitioner(partial(jnp.fft.ifft, axis=-1), yshard_specs_ifft)
        fft_Y = fft_partitioner(partial(jnp.fft.fft, axis=-2), xshard_specs_fft)
        ifft_Y = fft_partitioner(partial(jnp.fft.ifft, axis=-2), xshard_specs_ifft)
        
        fft_X, ifft_X = fft_custom_vjp(fft_X, ifft_X)
        fft_Y, ifft_Y = fft_custom_vjp(fft_Y, ifft_Y)
        
        def D_fft2d(x):
            x = fft_X(x)
            x = fft_Y(x)
            return x

        def D_ifft2d(x):
            x = ifft_Y(x)
            x = ifft_X(x)
            return x
    else:
        D_fft2d = fft_partitioner(jnp.fft.fft2, yshard_specs_fft)
        D_ifft2d = fft_partitioner(jnp.fft.ifft2, xshard_specs_ifft)
        D_fft2d, D_ifft2d = fft_custom_vjp(D_fft2d, D_ifft2d)

    return D_fft2d, D_ifft2d