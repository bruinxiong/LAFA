"""Wave propagation utilities using Angular Spectrum Method (ASM).
Provides `PropagationConfig` and factories to build propagation kernels and
functions for simulating wave fields on JAX.

Note I used functions (and function closure) extensively instead of class, 
the implementation mainly follows the philosophy of functional programming rather than the object-oriented programming.
You would see this makes the distributed implementation of the whole framework modular, clear and flexible. 
Arbitrary (hybrid) data and tensor parallism can be simply achieved by adjusting parameters of MeshShardingHelper without any other code rewriting
"""
import jax
import jax.numpy as jnp
import copy
from chex import Array
from functools import partial
from scalax.sharding import MeshShardingHelper
from utils.shardings import S, P
from dataclasses import dataclass
from typing import Callable, Optional
from omegaconf import OmegaConf


@dataclass
class PropagationConfig:
    """Configuration for angular-spectrum-based propagation and aperture/grid setup.

    Attributes:
        nx (int): number of pixels in x.
        ny (int): number of pixels in y.
        dx (float): pixel pitch in x (meters).
        dy (float): pixel pitch in y (meters).
        wvl (Array | float): wavelengths in meters; broadcast shape `(1, C, 1, 1, 1, 1, 1)`.
        wvl_intensity_profile (Array | float): relative per-wavelength intensity; broadcastable to `wvl`.
        f_number (Array | float): f-number; shape `(1, 1, 1, F, 1, 1, 1)` after packing.
        zo (Array | float): object distance in meters, `jnp.inf` for plane wave; shape `(-1, 1, 1, 1, 1, 1, 1)` when array.
        theta (Array | float): incidence angle along x in radians; shape `(1, 1, T, 1, 1, 1, 1)`.
        phi (Array | float): incidence angle along y in radians; shape `(1, 1, T, 1, 1, 1, 1)`.
        pad_factor (int): padding multiplier for frequency-domain propagation.
        upsample_ratio (int): grid upsample ratio.
        downsample_ratio (int): grid downsample ratio (sensor).
        dtype (jnp.dtype): base dtype for real arrays.
        limit_bw (bool): enable bandlimit.
        keep_padding (bool): keep padded borders after propagation.
        polarized (bool): whether to use 2 polarization dims (`pdim=2`).
        aperture_type (str): 'circular' | 'square' | 'rectangular'.
        fft_func (Callable): 2D FFT, default `jnp.fft.fft2`.
        ifft_func (Callable): 2D IFFT, default `jnp.fft.ifft2`.
    """
    nx: int    # number of pixels in x
    ny: int    # number of pixels in y
    dx: float  # pixel size in x
    dy: float  # pixel size in y
    wvl: Array | float  # wavelengths (1, C, 1, 1, 1)
    wvl_intensity_profile: Array | float = 1  # relative intensities at different wavelengths (1, C, 1, 1, 1)
    f_number: Array | float = 10  # f-number
    # zi: float  # image distance
    zo: Array | float = jnp.inf   # object distance
    theta: Array | float = 0    # angle of incidence wrt. x axis (in radian)
    phi: Array | float = 0      # angle of incidence wrt. y axis (in radian)
    pad_factor: int = 1
    upsample_ratio: int = 1     # ratio of upsample to high-resolution grid
    downsample_ratio: int = 1   # ratio of downsample to low-resolution grid (sensor)
    dtype: jnp.dtype = jnp.float32
    limit_bw: bool = True
    keep_padding: bool = False
    polarized: bool = False
    aperture_type: str = 'circular'  # circular/rectangular
    fft_func: Callable = jnp.fft.fft2
    ifft_func: Callable = jnp.fft.ifft2
    # sx: float = 0 # off-axis shift in x
    # sy: float = 0 # off-axis shift in y
    # qx: float = 0 # compensation for off-axis plane wave phase in x
    # qy: float = 0 # compensation for off-axis plane wave phase in y

    @property
    def cdtype(self):
        return jnp.complex64 if self.dtype == jnp.float32 else jnp.complex128
    
    def _shape(self, scale='mid'):
        if scale == 'high':
            ny = self.ny_upscaled
            nx = self.nx_upscaled
        elif scale == 'mid':
            ny = self.ny
            nx = self.nx
        elif scale == 'low':
            ny = self.ny_downscaled
            nx = self.nx_downscaled
        else:
            raise NotImplementedError(f"Unknown scale: {scale}")
        
        ny = ny * (self.pad_factor + 1) if self.keep_padding else ny
        nx = nx * (self.pad_factor + 1) if self.keep_padding else nx

        if isinstance(self.zo, Array):
            return (self.zo.shape[0], self.wvl.shape[1], self.theta.shape[2], self.f_number.shape[3], self.pdim, ny, nx)
        else:
            return (1, self.wvl.shape[1], self.theta.shape[2], self.f_number.shape[3], self.pdim, ny, nx)
    
    @property
    def shape(self):
        return self._shape(scale='mid')
    
    @property
    def shape_upscaled(self):
        return self._shape(scale='high')
    
    @property
    def shape_downscaled(self):
        return self._shape(scale='low')

    def __post_init__(self):
        object.__setattr__(self, 'wvl', jnp.array(self.wvl, dtype=self.dtype).reshape(1, -1, 1, 1, 1, 1, 1) if not isinstance(self.wvl, Array) else self.wvl.reshape(1, -1, 1, 1, 1, 1, 1))
        object.__setattr__(self, 'f_number', jnp.array(self.f_number, dtype=self.dtype).reshape(1, 1, 1, -1, 1, 1, 1) if not isinstance(self.f_number, Array) else self.f_number.reshape(1, 1, 1, -1, 1, 1, 1))
        
        if isinstance(self.zo, Array):
            object.__setattr__(self, 'zo', jnp.array(self.zo, dtype=self.dtype).reshape(-1, 1, 1, 1, 1, 1, 1) if not isinstance(self.zo, Array) else self.zo.reshape(-1, 1, 1, 1, 1, 1, 1))
        
        object.__setattr__(self, 'theta', jnp.array(self.theta, dtype=self.dtype).reshape(1, 1, -1, 1, 1, 1, 1) if not isinstance(self.theta, Array) else self.theta.reshape(1, 1, -1, 1, 1, 1, 1))
        object.__setattr__(self, 'phi', jnp.array(self.phi, dtype=self.dtype).reshape(1, 1, -1, 1, 1, 1, 1) if not isinstance(self.phi, Array) else self.phi.reshape(1, 1, -1, 1, 1, 1, 1))
        object.__setattr__(self, 'pdim', 2) if self.polarized else object.__setattr__(self, 'pdim', 1)
        
    def unpack(self):
        return self.nx, self.ny, self.wvl, self.zo, self.zi, self.dx, self.dy, self.sx, self.sy, self.qx, self.qy
    
    def pack(self):
        zo = tuple(self.zo.reshape(1, -1)[0].tolist()) if isinstance(self.zo, Array) or not jnp.isinf(self.zo) else self.zo 
        conf = OmegaConf.create({
            'nx': self.nx,
            'ny': self.ny,
            'dx': self.dx,
            'dy': self.dy,
            'wvl': tuple(self.wvl.reshape(1, -1)[0].tolist()),
            'f_number': self.f_number,
            'zo': zo,
            'zi': self.zi,
            'theta': tuple(self.theta.reshape(1, -1)[0].tolist()),
            'phi': tuple(self.phi.reshape(1, -1)[0].tolist()),
            'aperture_type': self.aperture_type,
            'polarized': self.polarized,
        })
        return conf
    
    def save(self, file_path):
        conf = self.pack()
        with open(file_path, 'w') as fp:
            OmegaConf.save(config=conf, f=fp.name)
            loaded = OmegaConf.load(fp.name)
            assert conf == loaded
            
    def summary(self):
        # jnp.set_printoptions(precision=4)
        
        str_summary = '\n' + \
        f'dtype: {self.dtype}' + '\n' + \
        f'Size : {self.Lx*1e3:.2f} x {self.Ly*1e3:.2f} mm^2' + '\n' + \
        f'Half cone angle : {self.half_cone_angle.max()*180/jnp.pi:.1f}' + '\n' + \
        f'Maximum diffraction angle : {self.max_diffraction_angle.max():.1f}' + '\n' + \
        f'Maximum incident angle : {self.max_incident_angle.max():.1f}' + '\n' + \
        f'Maximum incident angle w.o. alias : {self.max_incident_angle_wo_alias.max():.1f}' + '\n' + \
        f'Diffraction limited resolution : {self.diffraction_limited_resolution.max()*1e6:.2f} um' + '\n' + \
        f'FOV : {jnp.arctan(self.Lx / 2 / self.zi.min()) / jnp.pi * 180 * 2:.1f} x {jnp.arctan(self.Ly / 2 / self.zi.min()) / jnp.pi * 180 * 2:.1f}' + '\n' + \
        f'Maximum theta: {self.theta.max() * 180 / jnp.pi:.1f}' + '\n' + \
        f'Maximum phi: {self.phi.max() * 180 / jnp.pi:.1f}' + '\n' + \
        f'f_number : {self.f_number.squeeze()}' + '\n' + \
        f'NA : {self.NA.max():.2f}' + '\n' + \
        f'Fresnel number : {self.fresnel_number.max():.2f}' + '\n' + \
        f'zi (image distance) : {self.zi.squeeze()}' + '\n' + \
        f'zc (critical distance) : {self.zc.min():.2e}' + '\n' + \
        f'upsample_ratio : {self.upsample_ratio}' + '\n' + \
        f'downsample_ratio (sensor) : {self.downsample_ratio}' + '\n' + \
        f'pad_factor : {self.pad_factor}' + '\n' + \
        f'keep_padding : {self.keep_padding}' + '\n' + \
        f'aperture : {self.aperture_type}'  + '\n' + \
        f'polarized : {self.polarized}'
        return str_summary
    
    @property
    def Lx(self):
        return self.dx * (self.nx)
    
    @property
    def Ly(self):
        return self.dy * (self.ny)
    
    @property
    def zi(self):
        return self.f_number * self.Lx
    
    @property
    def zc(self):  # critical distance
        zc = 2 * self.nx_upscaled * self.dx_upscaled**2 / self.wvl * jnp.abs((1 - (self.wvl / 2 / self.dx_upscaled)**2 + 0j)**0.5)
        return zc
    
    @property
    def half_cone_angle(self):
        return jnp.arctan(self.Lx / 2 / self.zi)
    
    @property
    def max_incident_angle(self):
        return jnp.arctan(self.Lx / self.zi) / jnp.pi * 180
    
    @property
    def max_incident_angle_wo_alias(self):
        return jnp.arctan(self.Lx * self.pad_factor / self.zi) / jnp.pi * 180
    
    @property
    def max_diffraction_angle(self):
        return jnp.arcsin(self.wvl / (2 * self.dx_upscaled)) / jnp.pi * 180
    
    @property
    def diffraction_limited_resolution(self):
        return 1.22 * self.wvl.mean() * self.f_number
    
    @property
    def NA(self):
        return jnp.sin(self.half_cone_angle)
    
    @property
    def fresnel_number(self):
        return (self.Lx / 2)**2 / (self.zi * self.wvl.squeeze())
    
    @property
    def sx(self):
        object.__setattr__(self, '_sx', self.zi * jnp.tan(self.theta))
        return self._sx
    
    @property
    def sy(self):
        object.__setattr__(self, '_sy', self.zi * jnp.tan(self.phi))
        return self._sy
    
    @property
    def qx(self):
        vec = jnp.stack([jnp.tan(self.theta), jnp.tan(self.phi), jnp.ones_like(self.theta)], axis=0)
        qx, qy, _ = ( vec / jnp.sqrt( (vec**2).sum(axis=0, keepdims=True) ) ).reshape(3, 1, -1, 1, 1, 1, 1) * (jnp.pi * 2 / self.wvl)
        object.__setattr__(self, '_qx', qx[None])
        object.__setattr__(self, '_qy', qy[None])
        return self._qx
    
    @property
    def qy(self):
        vec = jnp.stack([jnp.tan(self.theta), jnp.tan(self.phi), jnp.ones_like(self.theta)], axis=0)
        qx, qy, _ = ( vec / jnp.sqrt( (vec**2).sum(axis=0, keepdims=True) ) ).reshape(3, 1, -1, 1, 1, 1, 1) * (jnp.pi * 2 / self.wvl)
        object.__setattr__(self, '_qx', qx[None])
        object.__setattr__(self, '_qy', qy[None])
        return self._qy
        
    @property
    def dx_upscaled(self):
        return self.dx / self.upsample_ratio
    
    @property
    def dy_upscaled(self):
        return self.dy / self.upsample_ratio
    
    @property
    def nx_upscaled(self):
        return int(self.nx * self.upsample_ratio + 1e-10)
    
    @property
    def ny_upscaled(self):
        return int(self.ny * self.upsample_ratio + 1e-10)
    
    @property
    def nx_downscaled(self):
        return int(self.nx / self.downsample_ratio + 1e-10)
    
    @property
    def ny_downscaled(self):
        return int(self.ny / self.downsample_ratio + 1e-10)
    
    @property
    def pad_yx(self):
        pad_x = int(self.nx_upscaled * self.pad_factor / 2)
        pad_y = int(self.ny_upscaled * self.pad_factor / 2)
        return pad_y, pad_x
    
    @property
    def nx_padded(self):
        return self.nx_upscaled + 2 * self.pad_yx[1]

    @property
    def ny_padded(self):
        return self.ny_upscaled + 2 * self.pad_yx[0]
    
    @property
    def pad_width(self):
        pad_y, pad_x = self.pad_yx
        padding_config = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (pad_y, pad_y), (pad_x, pad_x)]
        return padding_config
    
    def __deepcopy__(self, memo):
        # Create a new instance of the class without private attributes
        cls = self.__class__
        result = cls.__new__(cls)
        
        # Add the new instance to the memo dictionary
        memo[id(self)] = result
        
        # Copy each attribute
        for k, v in self.__dict__.items():
            if not k.startswith('_'):  # Exclude private attributes
                setattr(result, k, copy.deepcopy(v, memo))
        
        return result
    
    def get_grid(self, upsampled=False):
        if upsampled:
            xx, yy = get_grid(self.nx_upscaled, self.ny_upscaled, self.dx_upscaled, self.dy_upscaled, dtype=self.dtype)
        else:
            xx, yy = get_grid(self.nx, self.ny, self.dx, self.dy, dtype=self.dtype)
        return xx, yy
    
    def get_xy_coords(self, upsampled=False):
        if upsampled:
            x_coord = jnp.linspace(-1, 1, self.nx_upscaled, dtype=self.dtype) * self.Lx / 2
            y_coord = jnp.linspace(-1, 1, self.ny_upscaled, dtype=self.dtype) * self.Ly / 2
        else:
            x_coord = jnp.linspace(-1, 1, self.nx, dtype=self.dtype) * self.Lx / 2
            y_coord = jnp.linspace(-1, 1, self.ny, dtype=self.dtype) * self.Ly / 2
        return x_coord, y_coord
    
    def get_aperture(self, xy_grid=None):
        if xy_grid is None:
            xx, yy = self.get_grid(upsampled=False)
        else:
            xx, yy = xy_grid
        half_width_x = (self.nx) * self.dx / 2
        half_width_y = (self.ny) * self.dy / 2
        
        if self.aperture_type == 'circular':
            return circular_aperture(xx, yy, half_width_x)
        elif self.aperture_type == 'square':
            return square_aperture(xx, yy, half_width_x)
        elif self.aperture_type == 'rectangular':
            return rectangular_aperture(xx, yy, half_width_x, half_width_y)
        else:
            raise ValueError(f"Aperture type {self.aperture_type} not supported.")
        

def circular_aperture(xx, yy, radius):
    """Create circular aperture.

    Args:
        xx (Array): x-grid, shape `(1,1,1,1,1, ny, nx)`.
        yy (Array): y-grid, same shape as `xx`.
        radius (float): radius in meters.

    Returns:
        Array: mask with dtype of `xx`, shape as input grids.
    """
    distance = jnp.sqrt(xx**2 + yy**2)
    mask = distance <= radius
    return mask.astype(xx.dtype)


def square_aperture(xx, yy, half_width):
    """Returns a square aperture mask with half-width `half_width`."""
    mask = (jnp.abs(xx) <= half_width) & (jnp.abs(yy) <= half_width)
    return mask.astype(xx.dtype)


def rectangular_aperture(xx, yy, half_width_x, half_width_y):
    """Returns a rectangular aperture mask with half-widths `half_width_x`, `half_width_y`."""
    mask = (jnp.abs(xx) <= half_width_x) & (jnp.abs(yy) <= half_width_y)
    return mask.astype(xx.dtype)
    

def propagation_constant_factory(
    mesh: MeshShardingHelper,
    prop_cfg: PropagationConfig,
    return_values: Optional[bool] = False,
    H_sharding: Optional[P] = S.pspecs_dp_x,
    previous_H: Optional[Array] = None,  # previous H for memory reuse
):
    """Build ASM propagation kernel and wavefields.

    Args:
        mesh (MeshShardingHelper): sharding helper.
        prop_cfg (PropagationConfig): configuration for grids, wavelengths, and angles.
        return_values (bool): if True, return computed arrays instead of functions.
        H_sharding (Optional[P]): sharding spec for kernel `H`.
        previous_H (Optional[Array]): optionally donate a previous kernel.

    Returns:
        Union[Tuple[Callable, Callable, Callable], Tuple[Array, Array, Array, Array]]:
            If `return_values=False`: `(setup_H_and_wave_fields, setup_H, setup_wave_fields)`.
            If `return_values=True`: `(H, input_wave_field, post_correct_field, passband_ratio)`.
    """
    nx, ny, wvl, zo, zi, dx, dy, sx, sy, qx, qy = prop_cfg.unpack()
    nx_upscaled, ny_upscaled = prop_cfg.nx_upscaled, prop_cfg.ny_upscaled
    nx_padded, ny_padded = prop_cfg.nx_padded, prop_cfg.ny_padded
    dx_upscaled, dy_upscaled = prop_cfg.dx_upscaled, prop_cfg.dy_upscaled
    fft_func, ifft_func = prop_cfg.fft_func, prop_cfg.ifft_func

    if (not isinstance(zo, Array)) and jnp.isinf(zo):
        # @partial(mesh.sjit, out_shardings=(None, None),)
        @partial(mesh.sjit, out_shardings=(S.pspecs_y, S.pspecs_dp_post_y),)
        def setup_wave_fields():
            xx, yy = prop_cfg.get_grid(upsampled=True)
            aperture = prop_cfg.get_aperture((xx, yy))
            
            input_wave_field = (jnp.ones((1, 1, 1, 1, 1, ny_upscaled, nx_upscaled), dtype=prop_cfg.dtype) / (nx_upscaled * ny_upscaled) ** 0.5)
            # input_wave_field = input_wave_field * aperture / (aperture.sum() / nx_upscaled / ny_upscaled) ** 0.5
            input_wave_field = input_wave_field * aperture / (aperture.mean()) ** 0.5
            
            post_correct_field = jnp.exp(1j * (qx * xx + qy * yy))
            return input_wave_field, post_correct_field
    else:
        # @partial(mesh.sjit, out_shardings=(None, None),)
        @partial(mesh.sjit, out_shardings=(S.pspecs_dp_input_y, S.pspecs_dp_post_y),)
        def setup_wave_fields():  # Warning: float64 must be used for spherical wavefront
            xx, yy = prop_cfg.get_grid(upsampled=True)
            aperture = prop_cfg.get_aperture((xx, yy))
            
            sxo = - jnp.abs(zo) * jnp.tan(prop_cfg.theta)
            syo = - jnp.abs(zo) * jnp.tan(prop_cfg.phi)
            r = jnp.sqrt((xx - sxo) ** 2 + (yy - syo) ** 2 + zo**2)
            ks = jnp.pi * 2 / wvl
            spherical_phase = ((ks * r) % (jnp.pi * 2)).astype(prop_cfg.dtype)
            
            input_wave_field = jnp.exp(1j * spherical_phase) / (nx_upscaled * ny_upscaled)**0.5
            input_wave_field = input_wave_field * jnp.exp(1j * (- qx * xx - qy * yy))
            input_wave_field = input_wave_field * aperture / (aperture.sum() / nx_upscaled / ny_upscaled) ** 0.5
            
            post_correct_field = jnp.exp(1j * (qx * xx + qy * yy))
            return input_wave_field, post_correct_field
    
    @partial(
        mesh.sjit, 
        out_shardings=(H_sharding, None),
        donate_argnums=0,
    )
    def setup_H(H=None):  # ASM
        ks = 2 * jnp.pi / wvl  # spatial frequency
        kX, kY = get_frequencies(nx_padded, ny_padded, dx_upscaled, dy_upscaled, qx, qy, dtype=prop_cfg.dtype)
        k_z = jnp.sqrt(0j + ks**2 - kX**2 - kY**2)
        phase = k_z * zi + kX * sx + kY * sy
        H = jnp.exp(1j * phase)
        H_filter = get_bandlimit_filter((kX, kY), nx_padded, ny_padded, dx_upscaled, dy_upscaled)
        passband_ratio = H_filter.sum(axis=(-2, -1)).mean() / (H_filter.shape[-1] * H_filter.shape[-2])
        H = H * H_filter.astype(H.dtype)
        return H, passband_ratio

    @partial(mesh.sjit, donate_argnums=0)
    def setup_H_and_wave_fields(H=None):
        H, passband_ratio = setup_H(H)
        input_wave_field, post_correct_field = setup_wave_fields()
        return H, input_wave_field, post_correct_field, passband_ratio
    
    @jax.jit
    def _calculate_limits(s0, S, d, z, wvl):
        limit_p = ((s0 + 1 / (2 * d)) ** (-2) * z**2 + 1) ** (-1 / 2) / wvl
        limit_n = ((s0 - 1 / (2 * d)) ** (-2) * z**2 + 1) ** (-1 / 2) / wvl
        center = jnp.where(S < s0, (limit_p + limit_n) / 2, jnp.where(s0 <= -S, -(limit_p + limit_n) / 2, (limit_p - limit_n) / 2))
        width = jnp.where(S < s0, limit_p - limit_n, jnp.where(s0 <= -S, limit_n - limit_p, limit_p + limit_n))
        return center, width
    
    @jax.jit
    def get_bandlimit_filter(kXY, nx, ny, dx, dy):
        kX, kY = kXY
        Sx = (nx * dx)
        du = 1 / Sx
        Sy = (ny * dy)
        dv = 1 / Sy
        u0, u_width = _calculate_limits(sx, Sx, du, zi, wvl)
        v0, v_width = _calculate_limits(sy, Sy, dv, zi, wvl)
        fx_max = u_width / 2
        fy_max = v_width / 2
        fX, fY = kX / (jnp.pi * 2), kY / (jnp.pi * 2)
        H_filter = (jnp.abs(fX - u0) <= fx_max) * (jnp.abs(fY - v0) < fy_max)
        return H_filter

    if return_values:
        return setup_H_and_wave_fields(previous_H)
    else:
        return setup_H_and_wave_fields, setup_H, setup_wave_fields


def propagation_function_factory(
    mesh: MeshShardingHelper, 
    prop_cfg: PropagationConfig, 
):
    """Create forward propagation functions.

    Args:
        mesh (MeshShardingHelper): sharding helper.
        prop_cfg (PropagationConfig): configuration.

    Returns:
        Tuple[Callable, Callable]: `(forward_phase_profile, propagate)`.

    Notes:
        `forward_phase_profile(phase_profile, input_wave_field, H, post_correct_field) -> Array`
        `propagate(field, H) -> Array`
        The implementation of the propagator, i.e., angular spectrum method follows:
        Ritter, André. "Modified shifted angular spectrum method for numerical propagation at reduced spatial sampling rates." 
        Optics express 22.21 (2014): 26265-26276. 
        which is a sample-efficient version of shifted band-limited angular spectrum method widely used. 
    """
    pad_y, pad_x = prop_cfg.pad_yx
    pad_width = prop_cfg.pad_width
    fft_func, ifft_func = prop_cfg.fft_func, prop_cfg.ifft_func
    
    @partial(
        mesh.sjit, 
        args_sharding_constraint=(S.pspecs_dp_input_y, S.pspecs_dp_H_x),
        out_shardings=S.pspecs_dp_y,
        donate_argnums=0,
    )
    def propagate(field, H):
        U = fft_func(field)  # Perform 2D FFT
        E_k_prop = U * H
        E_prop = ifft_func(E_k_prop)  # Perform 2D inverse FFT
        return E_prop
    
    if prop_cfg.pad_factor != 0:
        @partial(
            mesh.sjit,
            out_shardings=S.pspecs_dp_y,
            args_sharding_constraint=(S.pspecs_dp_y_phase, S.pspecs_dp_input_y, S.pspecs_dp_H_x, S.pspecs_dp_post_y),
            donate_argnums=0,
        )
        def forward_phase_profile(phase_profile, input_wave_field, H, post_correct_field):
            field = input_wave_field * jnp.exp(1j * phase_profile)
            field_padded = jnp.pad(field, pad_width=pad_width, mode="constant", constant_values=0)
            # field_padded = jnp.fft.ifftshift(field_padded, axes=(-2, -1))
            propagated_field = propagate(field_padded, H)
            # propagated_field = jnp.fft.fftshift(propagated_field, axes=(-2, -1))
            if not prop_cfg.keep_padding: # off-axis propagation is not implemented in keep padding mode 
                propagated_field = propagated_field[..., pad_y:-pad_y, pad_x:-pad_x]
                propagated_field = propagated_field * post_correct_field #jnp.exp(1j * (qx * xx + qy * yy))
                
            return propagated_field
    else:
        @partial(
            mesh.sjit,
            out_shardings=S.pspecs_dp_y,
            args_sharding_constraint=(None, None, S.pspecs_dp_H_x, S.pspecs_dp_post_y),
            donate_argnums=0,
        )
        def forward_phase_profile(phase_profile, input_wave_field, H, post_correct_field):
            field = input_wave_field * jnp.exp(1j * phase_profile)
            propagated_field = propagate(field, H)
            propagated_field = propagated_field * post_correct_field #jnp.exp(1j * (qx * xx + qy * yy))
            return propagated_field
    
    return forward_phase_profile, propagate


def get_xy_coords(nx, ny, dx, dy, dtype=jnp.float32):
    """Compute 1D coordinates.

    Args:
        nx (int), ny (int): grid sizes.
        dx (float), dy (float): pixel pitches (m).
        dtype (jnp.dtype): array dtype.

    Returns:
        Tuple[Array, Array]: `x` shape `(nx,)`, `y` shape `(ny,)`, units meters.
    """
    Lx = (dx * (nx))
    Ly = (dy * (ny))
    x = jnp.linspace(-1, 1, nx, dtype=dtype) * Lx / 2
    y = jnp.linspace(-1, 1, ny, dtype=dtype) * Ly / 2
    return x, y


def get_grid(nx, ny, dx, dy, dtype=jnp.float32):
    """Create 2D meshgrid with broadcasting dims.

    Args:
        nx, ny (int): grid sizes.
        dx, dy (float): pixel pitches (m).
        dtype (jnp.dtype): dtype.

    Returns:
        Tuple[Array, Array]: `xx`, `yy` shape `(1,1,1,1,1, ny, nx)`.
    """
    x, y = get_xy_coords(nx, ny, dx, dy, dtype=dtype)
    xx, yy = jnp.meshgrid(x, y, indexing="xy")
    return xx[None, None, None, None, None, ...], yy[None, None, None, None, None, ...]


def cartesian_to_polar(x, y):
    """Cartesian to polar conversion.

    Args:
        x (Array): x coordinates.
        y (Array): y coordinates.

    Returns:
        Tuple[Array, Array]: `r`, `phi` with same shape as inputs.
    """
    r = jnp.sqrt(x**2 + y**2)
    phi = jnp.arctan2(y, x)
    return r, phi


def polar_to_cartesian(r, phi):
    """Polar to Cartesian conversion.

    Args:
        r (Array): radius.
        phi (Array): angle in radians.

    Returns:
        Tuple[Array, Array]: `x`, `y` with same shape as inputs.
    """
    x = r * jnp.cos(phi)
    y = r * jnp.sin(phi)
    return x, y


def get_frequencies(nx, ny, dx, dy, qx=0, qy=0, dtype=jnp.float32):
    """Spatial frequency grids.

    Args:
        nx, ny (int): grid sizes.
        dx, dy (float): pixel pitches (m).
        qx, qy (float | Array): optional offsets (rad/m), broadcastable to grids.
        dtype (jnp.dtype): dtype.

    Returns:
        Tuple[Array, Array]: `kX`, `kY` shape `(1,1,1,1,1, ny, nx)`, units rad/m.
    """
    kx = jnp.fft.fftfreq(n=nx, d=dx, dtype=dtype) * 2 * jnp.pi
    ky = jnp.fft.fftfreq(n=ny, d=dy, dtype=dtype) * 2 * jnp.pi
    kX, kY = jnp.meshgrid(kx, ky, indexing="xy")
    return kX[None, None, None, None, None, ...] + qx, kY[None, None, None, None, None, ...] + qy


def get_normalized_freq(nx, ny, dx, dy, wv, dtype=jnp.float32):
    fx_norm = jnp.fft.fftfreq(n=nx, d=dx / wv, dtype=dtype)
    fy_norm = jnp.fft.fftfreq(n=ny, d=dy / wv, dtype=dtype)
    fX_norm, fY_norm = jnp.meshgrid(fx_norm, fy_norm, indexing="xy")
    return fX_norm[None, None, None, None, None, ...], fY_norm[None, None, None, None, None, ...]
