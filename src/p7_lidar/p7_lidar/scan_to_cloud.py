import os
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2


class ScanToCloud(Node):
    def __init__(self):
        super().__init__('scan_to_cloud')
        self.declare_parameter('output_file', '/home/p7-echolocation/lidar_data/lidar_cloud.ply')
        self.output_file = self.get_parameter('output_file').value
        self.points = []
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.pub = self.create_publisher(PointCloud2, '/cloud', 10)

    def on_scan(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        ok = np.isfinite(ranges) & (ranges > msg.range_min) & (ranges < msg.range_max)
        r, a = ranges[ok], angles[ok]
        pts = np.column_stack((r * np.cos(a), r * np.sin(a), np.zeros_like(r)))

        self.pub.publish(point_cloud2.create_cloud_xyz32(msg.header, pts.tolist()))
        self.points.append(pts)

    def save(self):
        if not self.points:
            self.get_logger().warn('No points received, nothing saved')
            return
        pts = np.vstack(self.points)
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        with open(self.output_file, 'w') as f:
            f.write('ply\nformat ascii 1.0\n')
            f.write(f'element vertex {len(pts)}\n')
            f.write('property float x\nproperty float y\nproperty float z\nend_header\n')
            np.savetxt(f, pts, fmt='%.4f')
        self.get_logger().info(f'Saved {len(pts)} points to {self.output_file}')


def main():
    rclpy.init()
    node = ScanToCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()