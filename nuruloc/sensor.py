"""LiDAR description and measurement-model parameters."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class LidarSpec:
    """A planar scanning LiDAR. Defaults match a Slamtec RPLIDAR A1."""

    n_beams: int = 360
    angle_min: float = -math.pi
    angle_increment: float = 2 * math.pi / 360
    max_range: float = 12.0
    min_range: float = 0.15
    noise_std: float = 0.02      # simulation only
    dropout_prob: float = 0.02   # simulation only: reading lost -> max range
    clutter_prob: float = 0.02   # simulation only: unexpected short return

    @property
    def angles(self):
        return (self.angle_min + np.arange(self.n_beams) * self.angle_increment).astype(np.float32)

    @classmethod
    def from_ros(cls, angle_min, angle_increment, n_beams, range_max, range_min=0.0):
        """Build from the fields of a ``sensor_msgs/LaserScan`` message."""
        return cls(n_beams=int(n_beams), angle_min=float(angle_min),
                   angle_increment=float(angle_increment),
                   max_range=float(range_max), min_range=float(range_min))


@dataclass
class BeamModel:
    """Beam measurement model; names follow ROS 2 nav2_amcl parameters."""

    z_hit: float = 0.80
    z_short: float = 0.05
    z_max: float = 0.05
    z_rand: float = 0.10
    sigma_hit: float = 0.10
    lambda_short: float = 0.10
