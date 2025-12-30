"""Interpolation kernels adapted from ResizeRight.
Provides cubic, Lanczos, linear, and box kernels with support sizes.
"""
from math import pi

USE_TORCH = False

if USE_TORCH:
    numpy = None
    import torch
else:
    torch = None
    import numpy


def set_framework_dependencies(x):
    """Resolve framework-dependent helpers and epsilon value."""
    to_dtype = lambda a: a
    fw = numpy
    eps = fw.finfo(fw.float32).eps
    return fw, to_dtype, eps


def support_sz(sz):
    """Decorator attaching `support_sz` attribute to kernel functions."""
    def wrapper(f):
        f.support_sz = sz
        return f
    return wrapper


@support_sz(4)
def cubic(x):
    """Cubic interpolation kernel."""
    fw, to_dtype, eps = set_framework_dependencies(x)
    absx = fw.abs(x)
    absx2 = absx ** 2
    absx3 = absx ** 3
    return ((1.5 * absx3 - 2.5 * absx2 + 1.) * to_dtype(absx <= 1.) +
            (-0.5 * absx3 + 2.5 * absx2 - 4. * absx + 2.) *
            to_dtype((1. < absx) & (absx <= 2.)))


@support_sz(4)
def lanczos2(x):
    """Lanczos-2 interpolation kernel."""
    fw, to_dtype, eps = set_framework_dependencies(x)
    return (((fw.sin(pi * x) * fw.sin(pi * x / 2) + eps) /
            ((pi**2 * x**2 / 2) + eps)) * to_dtype(abs(x) < 2))


@support_sz(6)
def lanczos3(x):
    """Lanczos-3 interpolation kernel."""
    fw, to_dtype, eps = set_framework_dependencies(x)
    return (((fw.sin(pi * x) * fw.sin(pi * x / 3) + eps) /
            ((pi**2 * x**2 / 3) + eps)) * to_dtype(abs(x) < 3))


@support_sz(2)
def linear(x):
    """Linear interpolation kernel."""
    fw, to_dtype, eps = set_framework_dependencies(x)
    return ((x + 1) * to_dtype((-1 <= x) & (x < 0)) + (1 - x) *
            to_dtype((0 <= x) & (x <= 1)))


@support_sz(1)
def box(x):
    """Box (nearest) interpolation kernel."""
    fw, to_dtype, eps = set_framework_dependencies(x)
    return to_dtype((-1 <= x) & (x < 0)) + to_dtype((0 <= x) & (x <= 1))


nearest = box