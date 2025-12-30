"""Metrics and tracking utilities.
Provides `MetricTracker`, PSNR/NPSNR, normalization and scale/bias correction.
"""
import numpy as np
import jax
import jax.numpy as jnp
from collections import OrderedDict


class MetricTracker:
    """Track metrics over updates and report averages.

    Methods:
        update(key, value, n=1): accumulate metric.
        avg(key): average value.
        result(instant=False): dict of averages or instant values.
        summary(format_str="{:.3f}", instant=False): formatted values.
    """
    def __init__(self):
        self._data = {}
        self.reset()

    def reset(self):
        self._data = {}

    def update(self, key, value, n=1):
        if key not in self._data.keys():
            self._data[key] = {"total": 0, "count": 0}
        self._data[key]["total"] += value * n
        self._data[key]["count"] += n
        self._data[key]["value"] = value

    def avg(self, key):
        return self._data[key]["total"] / self._data[key]["count"]

    def __getitem__(self, key):
        return self.avg(key)

    def result(self, instant=False):
        if instant:
            return OrderedDict({k: self._data[k]["value"] for k in self._data.keys()})
        else:
            return OrderedDict(
                {
                    k: self._data[k]["total"] / self._data[k]["count"]
                    for k in self._data.keys()
                }
            )

    def summary(self, format_str="{:.3f}", instant=False):
        items = OrderedDict(
            {k: format_str.format(v) for k, v in self.result(instant).items()}
        )
        return items


def peak_signal_noise_ratio(image_true, image_test, data_range=1):
    """Compute PSNR between images.

    Args:
        image_true (jnp.ndarray): ground truth.
        image_test (jnp.ndarray): test image.
        data_range (float): max-min value range.

    Returns:
        jnp.ndarray: PSNR values per batch/channel.
    """
    if image_test.ndim > 2:
        if image_true.ndim == 2:
            image_true = image_true[None, ...]
        image_true = image_true.reshape(image_true.shape[0], -1)
        image_test = image_test.reshape(image_test.shape[0], -1)
    else:
        image_true = image_true.flatten()
        image_test = image_test.flatten()
    
    err = jnp.mean((image_true - image_test)**2, axis=-1)
    psnr_values = 10 * jnp.log10((data_range ** 2) / err)
    return psnr_values


def npsnr(gt, estimate, data_range=1):
    """Normalized PSNR with per-sample optimal scaling.

    Args:
        gt (jnp.ndarray): ground truth.
        estimate (jnp.ndarray): estimated image.
        data_range (float): value range.

    Returns:
        jnp.ndarray: NPSNR values.
    """
    # eps = jnp.finfo(gt.dtype).eps
    eps = 0
    estimate = estimate / estimate.max(axis=(-2, -1), keepdims=True)  # ensure jnp.sum(estimate**2) >> eps
    alpha = jnp.sum(gt * estimate, axis=(-2, -1), keepdims=True) / (jnp.sum(estimate**2, axis=(-2, -1), keepdims=True) + eps)
    psnr_values = peak_signal_noise_ratio(gt, estimate * alpha, data_range=data_range)
    return psnr_values


def normalize(x, data_range=1):
    """Normalize array to `[0, data_range]` per-sample.

    Args:
        x (jnp.ndarray): input array.
        data_range (float): target range.

    Returns:
        jnp.ndarray: normalized array.
    """
    x_normalized = (x - x.min(axis=(-2, -1), keepdims=True)) / (x.max(axis=(-2, -1), keepdims=True) - x.min(axis=(-2, -1), keepdims=True)) * data_range
    return x_normalized % data_range


def correct_scale_bias(x, y):
    """Linear scale-bias correction solving `a*x + b ≈ y` in LS sense.

    Args:
        x (jnp.ndarray): input values.
        y (jnp.ndarray): target values.

    Returns:
        Tuple[jnp.ndarray, float, float]: corrected `x`, scale `a`, bias `b`.
    """
    x_flat = x.flatten()
    y_flat = y.flatten()
    ym = y.mean()
    xm = x.mean()
    a = (x_flat * (y_flat - ym)).sum() / (x_flat * (x_flat - xm)).sum()
    b = (y_flat - a * x_flat).mean()
    return a*x+b, a, b
