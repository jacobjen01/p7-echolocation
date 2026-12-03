#ROS 2 node: /echo_scan + TF (odom -> mic_array, e.g. from spot_odometry_publisher) -> /echo_map (nav_msgs/OccupancyGrid).
#Foxglove: add /echo_map in the 3D panel, display frame odom.
import array
import math

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from p7_echo_scan.mapping import EchoGrid


class EchoMapNode(Node):

    def __init__(self):
        super().__init__('echo_map')
        self.map_frame = self.declare_parameter('map_frame', 'odom').value
        size = self.declare_parameter('size_m', 20.0).value
        self.grid = EchoGrid(size, self.declare_parameter('resolution_m', 0.05).value)
        #clearing speed: a sure cell (max_logodds) needs max/|free| passing rays to vanish (3.5 / 0.4: ~9 scans, ~1 s)
        self.grid.l_free = self.declare_parameter('free_logodds', self.grid.l_free).value
        self.grid.l_max = self.declare_parameter('max_logodds', self.grid.l_max).value
        self.tf = Buffer()
        #own thread and own node (None): TF must keep arriving while a scan waits for its pose. Passing this node
        #put it in two executors, scans then blocked TF and the buffer fell ~4 s behind: no pose, map frozen
        self.tf_listener = TransformListener(self.tf, None, spin_thread=True)
        self.create_subscription(LaserScan, 'echo_scan', self.on_scan, 10)
        self.publisher = self.create_publisher(OccupancyGrid, 'echo_map', 1)
        self.create_timer(self.declare_parameter('publish_period_s', 0.5).value, self.publish)
        self.get_logger().info(f'{size:.0f} x {size:.0f} m map in {self.map_frame}')

    def on_scan(self, scan):
        try:  #where the mic array was when this chirp went out
            t = self.tf.lookup_transform(self.map_frame, scan.header.frame_id, Time.from_msg(scan.header.stamp),
                                         timeout=rclpy.duration.Duration(seconds=0.2))
        except TransformException as e:
            self.get_logger().warn(f'no pose for the scan: {e}', throttle_duration_sec=5.0)
            return
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        angles = scan.angle_min + scan.angle_increment * np.arange(len(scan.ranges))
        self.grid.add_scan(t.transform.translation.x, t.transform.translation.y, yaw, angles,
                           np.array(scan.ranges), np.array(scan.intensities), scan.range_min)

    def publish(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.grid.res
        occupancy, row, col = self.grid.occupancy()  #only the explored rectangle
        msg.info.height, msg.info.width = occupancy.shape
        msg.info.origin.position.x = self.grid.origin + col * self.grid.res
        msg.info.origin.position.y = self.grid.origin + row * self.grid.res
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', occupancy.tobytes())  #a list of 160,000 ints is slow in rclpy
        self.publisher.publish(msg)


def main():
    rclpy.init()
    node = EchoMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
