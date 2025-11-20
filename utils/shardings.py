"""Sharding utilities for distributed JAX computations.
Defines common `PartitionSpec` aliases used across the project and helpers to
query mesh dimensions by axis names.
"""
import jax
import numpy as np
from scalax.sharding import PartitionSpec as P
from scalax.sharding import MeshShardingHelper


class S:
    """Partition spec aliases for named axes.
    Attributes map semantic names to dimension partitioning for 7D tensors.
    
    zo: object distance
    wvl: wavelength
    angle: incident angle
    zi: image distance
    polar: polarization
    tp: tensor parallel axis (could be either x or y axis)
    """
    pspecs_dp = P('zo', 'wvl', 'angle', 'zi', 'polar', None, None)
    pspecs_dp_y = P('zo', 'wvl', 'angle', 'zi', 'polar', 'tp', None)
    pspecs_dp_y_phase = P(None, 'wvl', None, None, 'polar', 'tp', None)
    pspecs_dp_x = P('zo', 'wvl', 'angle', 'zi', 'polar', None, 'tp')
    pspecs_dp_input_y = P('zo', 'wvl', None, None, 'polar', 'tp', None)
    pspecs_dp_input_x = P('zo', 'wvl', None, None, 'polar', None, 'tp')
    pspecs_dp_post_y = P(None, 'wvl', 'angle', None, 'polar', 'tp', None)
    pspecs_dp_H_x = P(None, 'wvl', 'angle', 'zi', None, None, 'tp')
    pspecs_y = P(None, None, None, None, None, 'tp', None)
    pspecs_x = P(None, None, None, None, None, None, 'tp')
    pspecs_y_2d = P('tp', None)
    pspecs_x_2d = P(None, 'tp')


def get_mesh_dim_by_name(mesh: MeshShardingHelper, axis_name: str):
    """Return the size of a named axis in the device mesh.

    Args:
        mesh (MeshShardingHelper): sharding helper with `axis_names` and `axis_dims`.
        axis_name (str): name of the axis (e.g., 'zo', 'wvl', 'tp').

    Returns:
        int: dimension size of the axis.
    """
    axis_dims = mesh.axis_dims
    mesh_shape = np.arange(jax.device_count()).reshape(axis_dims).shape
    return mesh_shape[mesh.axis_names.index(axis_name)]


def get_mesh_dims(mesh: MeshShardingHelper):
    """Convenience helper returning all DP/TP mesh axis sizes.

    Args:
        mesh (MeshShardingHelper): sharding helper.

    Returns:
        Tuple[int, int, int, int, int, int]: `(zo, wvl, angle, zi, polar, tp)` sizes.
    """
    dp_zo_dim = get_mesh_dim_by_name(mesh, 'zo')
    dp_wvl_dim = get_mesh_dim_by_name(mesh, 'wvl')
    dp_angle_dim = get_mesh_dim_by_name(mesh, 'angle')
    dp_zi_dim = get_mesh_dim_by_name(mesh, 'zi')
    dp_polar_dim = get_mesh_dim_by_name(mesh, 'polar')
    tp_dim = get_mesh_dim_by_name(mesh, 'tp')
    return dp_zo_dim, dp_wvl_dim, dp_angle_dim, dp_zi_dim, dp_polar_dim, tp_dim
