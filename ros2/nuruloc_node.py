#!/usr/bin/env python3
"""ROS 2 node: NuruLoc as a drop-in GPU localizer (AMCL-style topics).

Subscribes:  /map   (nav_msgs/OccupancyGrid, transient local)
             /scan  (sensor_msgs/LaserScan)      e.g. from rplidar_ros
             /odom  (nav_msgs/Odometry)          wheel odometry
Publishes:   /nuruloc/pose       (geometry_msgs/PoseWithCovarianceStamped)
             /nuruloc/particles  (geometry_msgs/PoseArray, subsampled)
             TF map -> odom       (so RViz / Nav2 can use it)
Services:    /nuruloc/global_localization (std_srvs/Empty)  re-spread particles

Run (after `source /opt/ros/<distro>/setup.bash` and installing nuruloc):
    python3 ros2/nuruloc_node.py --ros-args -p particles:=50000 -p backend:=cuda

STATUS: written against the rclpy API but NOT tested on a robot or in ROS 2
in this repository (no ROS install in the build environment). Treat it as the
starting point for the hardware phase of the project (see docs/REPORT.md, Ch. 7).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty
from tf2_ros import TransformBroadcaster

from nuruloc import LidarSpec, MCLParams, OccupancyMap, ParticleFilter


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def quat(yaw):
    from geometry_msgs.msg import Quaternion
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


class NuruLocNode(Node):
    def __init__(self):
        super().__init__("nuruloc")
        self.declare_parameter("particles", 20000)
        self.declare_parameter("backend", "auto")
        self.declare_parameter("beam_stride", 4)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.pf = None
        self.omap = None
        self.last_odom = None
        self.latest_odom = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "map", self.on_map, latched)
        self.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "nuruloc/pose", 10)
        self.pub_cloud = self.create_publisher(PoseArray, "nuruloc/particles", 1)
        self.tf = TransformBroadcaster(self)
        self.create_service(Empty, "nuruloc/global_localization", self.on_global)
        self.get_logger().info("NuruLoc waiting for /map ...")

    def on_map(self, msg):
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        grid = np.full(data.shape, 2, np.uint8)  # unknown
        grid[(data >= 0) & (data < 25)] = 0
        grid[data >= 65] = 1
        # NOTE: assumes an un-rotated map origin, as produced by slam_toolbox / map_saver
        self.omap = OccupancyMap(grid, info.resolution,
                                 (info.origin.position.x, info.origin.position.y))
        self.get_logger().info(f"map {info.width}x{info.height} @ {info.resolution} m received")
        self.pf = None  # (re)built on the first scan, when the LiDAR geometry is known

    def on_odom(self, msg):
        p = msg.pose.pose
        self.latest_odom = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_global(self, req, resp):
        if self.pf is not None:
            self.pf.init_global()
            self.get_logger().info("particles re-spread over the whole map")
        return resp

    def on_scan(self, msg):
        if self.omap is None or self.latest_odom is None:
            return
        if self.pf is None:
            lid = LidarSpec.from_ros(msg.angle_min, msg.angle_increment, len(msg.ranges),
                                     msg.range_max, msg.range_min)
            prm = MCLParams(beam_stride=self.get_parameter("beam_stride").value)
            self.pf = ParticleFilter(self.omap, lid, self.get_parameter("particles").value,
                                     backend=self.get_parameter("backend").value, params=prm)
            self.pf.init_global()
            self.last_odom = self.latest_odom
            self.get_logger().info(f"filter ready on backend '{self.pf.backend.name}'")
        r = np.asarray(msg.ranges, dtype=np.float32)
        r[~np.isfinite(r)] = msg.range_max
        est = self.pf.step(self.last_odom, self.latest_odom, r)
        self.last_odom = self.latest_odom
        self.publish(est, msg.header.stamp)

    def publish(self, est, stamp):
        x, y, th, sx, sy, _ = est
        mf = self.get_parameter("map_frame").value
        out = PoseWithCovarianceStamped()
        out.header.stamp, out.header.frame_id = stamp, mf
        out.pose.pose.position.x, out.pose.pose.position.y = float(x), float(y)
        out.pose.pose.orientation = quat(th)
        cov = [0.0] * 36
        cov[0], cov[7] = sx * sx, sy * sy
        out.pose.covariance = cov
        self.pub_pose.publish(out)

        cloud = PoseArray()
        cloud.header = out.header
        for px, py, pth in self.pf.particles()[:: max(1, self.pf.n_particles // 2000)]:
            ps = Pose()
            ps.position.x, ps.position.y = float(px), float(py)
            ps.orientation = quat(float(pth))
            cloud.poses.append(ps)
        self.pub_cloud.publish(cloud)

        # map -> odom = (map -> base) * (odom -> base)^-1
        ox, oy, oth = self.latest_odom
        dth = th - oth
        c, s = math.cos(dth), math.sin(dth)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id = stamp, mf
        t.child_frame_id = self.get_parameter("odom_frame").value
        t.transform.translation.x = float(x - (c * ox - s * oy))
        t.transform.translation.y = float(y - (s * ox + c * oy))
        t.transform.rotation = quat(dth)
        self.tf.sendTransform(t)


def main():
    rclpy.init()
    node = NuruLocNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
