"""Tests for distributed 2D FFT/iFFT with JAX sharding.

Verifies numerical consistency between sharded and direct FFT/iFFT results,
including loss/gradient checks, across available devices.
"""

import sys
import os

# Add the parent directory of ops to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import numpy as np
import jax
from jax import jit, value_and_grad
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P, NamedSharding, Mesh
from jax.experimental import mesh_utils
from utils.dfft import dfft_factory

jax.config.update("jax_enable_x64", True)

num_devices = len(jax.devices())
devices = mesh_utils.create_device_mesh((num_devices,))
mesh = Mesh(devices, axis_names=("tp",))
yshard_specs = P(None, None, "tp", None)
xshard_specs = P(None, None, None, "tp")
y_sharding = NamedSharding(mesh, yshard_specs)
x_sharding = NamedSharding(mesh, xshard_specs)

D_fft2d, D_ifft2d = dfft_factory(yshard_specs, xshard_specs, xshard_specs, yshard_specs)
D_fft2d = jit(D_fft2d, in_shardings=y_sharding, out_shardings=x_sharding)
D_ifft2d = jit(D_ifft2d, in_shardings=x_sharding, out_shardings=y_sharding)


class TestFFTSharding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Prepare complex-valued test data for FFT/iFFT consistency checks."""
        cls.N = 512
        cls.shape = (2, 4, cls.N, cls.N)
        real_part = np.random.randn(*cls.shape)
        imaginary_part = np.random.randn(*cls.shape)
        cls.x = np.asarray(real_part + 1j * imaginary_part, dtype=np.complex128)
        
    def test_fft_ifft_consistency(self):
        """FFT followed by iFFT should reconstruct the original array (sharded)."""
        with mesh:
            x_sharded = jax.device_put(self.x, y_sharding)
            fft_x = D_fft2d(x_sharded)
            ifft_x = D_ifft2d(fft_x)
            np.testing.assert_allclose(x_sharded, ifft_x, atol=1e-5)

    def test_sharding_consistency(self):
        """Sharded FFT/iFFT match direct JAX FFT/iFFT numerically."""
        fft_x_direct = jnp.fft.fft2(self.x)
        ifft_x_direct = jnp.fft.ifft2(fft_x_direct)
        with mesh:
            x_sharded = jax.device_put(self.x, y_sharding)
            fft_x_sharded = D_fft2d(x_sharded)
            ifft_x_sharded = D_ifft2d(fft_x_sharded)
            np.testing.assert_allclose(ifft_x_sharded, ifft_x_direct, atol=1e-3, rtol=1e-3)
            np.testing.assert_allclose(fft_x_sharded, fft_x_direct, atol=1e-3, rtol=1e-3)

    def test_loss_and_gradient_consistency(self):
        """Loss and gradients from sharded FFT match direct FFT."""
        def f_ref(x):
            return jnp.abs(jnp.fft.fft2(x)).mean()

        def f(x):
            return jnp.abs(D_fft2d(x)).mean()

        loss_ref, grads_ref = value_and_grad(f_ref, argnums=0)(self.x)
        with mesh:
            x_sharded = jax.device_put(self.x, y_sharding)
            loss, grads = value_and_grad(f, argnums=0)(x_sharded)
            self.assertAlmostEqual(loss_ref, loss, places=5)
            np.testing.assert_allclose(grads_ref, grads, atol=1e-5, rtol=1e-5)

    def test_loss_and_gradient_consistency_ifft(self):
        """Loss and gradients from sharded iFFT match direct iFFT."""
        def fi_ref(x):
            return jnp.abs(jnp.fft.ifft2(x)).mean()

        def fi(x):
            return jnp.abs(D_ifft2d(x)).mean()

        loss_ref, grads_ref = value_and_grad(fi_ref, argnums=0)(self.x)
        with mesh:
            x_sharded = jax.device_put(self.x, x_sharding)
            loss, grads = value_and_grad(fi, argnums=0)(x_sharded)
            self.assertAlmostEqual(loss_ref, loss, places=5)
            np.testing.assert_allclose(grads_ref, grads, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
