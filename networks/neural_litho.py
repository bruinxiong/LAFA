"""Neural lithography models.
The network is designed as simple as possible but not simpler to balance the effectiveness and compute cost.
"""

import jax.numpy as jnp
import einops
from flax import linen as nn
from functools import partial
from typing import Sequence


class PixelShuffle(nn.Module):
    scale_factor: int

    def setup(self):
        self.layer = partial(
            einops.rearrange,
            pattern="b h w (h2 w2 c) -> b (h h2) (w w2) c",
            h2=self.scale_factor,
            w2=self.scale_factor,
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.layer(x)


class D2FNet3D(nn.Module):
    """A minimal residual CNN with pixel-shuffle upsampling.

    Args:
        upsample_ratio: integer upsampling factor.
        kernel_sizes: per-layer conv kernel sizes.
        features: per-layer channel counts.
    """
    upsample_ratio: int
    kernel_sizes: Sequence[int] = (3, 3, 3)
    features: Sequence[int] = (100, 100, 100)

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.Conv(features=self.features[0], kernel_size=(self.kernel_sizes[0], self.kernel_sizes[0]), padding='SAME')(x)
        x = nn.relu(x)
        for ks, feat in zip(self.kernel_sizes[1:], self.features[1:]):
            _x = x
            x = nn.Conv(features=feat, kernel_size=(ks, ks), padding='SAME')(x)
            x = nn.relu(x) + _x
        x = nn.Conv(features=self.upsample_ratio**2, kernel_size=(1, 1), padding='SAME')(x)
        x = x + residual
        x = PixelShuffle(scale_factor=self.upsample_ratio)(x)
        return x
