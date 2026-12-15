"""NuruLoc: GPU-accelerated Monte Carlo Localization for 2-D LiDAR robots.

*Nuru* is Swahili for "light": the filter casts millions of LiDAR rays per
update to work out where the robot is.
"""
from .backends import available_backends, cuda_available, get_backend
from .filter import MCLParams, ParticleFilter
from .maps import (WAREHOUSE_WAYPOINTS, OccupancyMap, load_ros_map,
                   make_warehouse_map, save_ros_map)
from .sensor import BeamModel, LidarSpec

__version__ = "0.1.0"
__all__ = [
    "ParticleFilter", "MCLParams", "OccupancyMap", "make_warehouse_map",
    "load_ros_map", "save_ros_map", "WAREHOUSE_WAYPOINTS", "LidarSpec",
    "BeamModel", "available_backends", "cuda_available", "get_backend",
]
