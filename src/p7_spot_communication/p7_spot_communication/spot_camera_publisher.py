"""Grab a low-resolution JPEG from each of Spot's cameras at a fixed rate and
publish it as sensor_msgs/CompressedImage on /spot/camera/<source>/compressed.

Spot's image service doesn't support resize_ratio on all firmware, so images are
fetched at full resolution and downscaled + re-encoded here with OpenCV.
View with e.g.
    ros2 run rqt_image_view rqt_image_view
"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage

import bosdyn.client
from bosdyn.api import image_pb2
from bosdyn.client.image import ImageClient, build_image_request

# Spot's five body cameras (grey-scale fisheye, 640x480 at full resolution).
DEFAULT_SOURCES = [
    'frontleft_fisheye_image',
    'frontright_fisheye_image',
    'left_fisheye_image',
    'right_fisheye_image',
    'back_fisheye_image',
]


class SpotCameraPublisher(Node):

    def __init__(self):
        super().__init__('spot_camera_publisher')

        self.declare_parameter('hostname', '10.0.0.3')
        self.declare_parameter('username', 'admin')
        self.declare_parameter('password', '4xdse9mz1qut')
        self.declare_parameter('sources', DEFAULT_SOURCES)
        self.declare_parameter('period_sec', 1.0)
        # 0.5 -> 320x240 from the 640x480 fisheyes
        self.declare_parameter('resize_ratio', 0.5)
        self.declare_parameter('jpeg_quality', 50.0)

        hostname = self.get_parameter('hostname').value
        self.sources = list(self.get_parameter('sources').value)
        period = self.get_parameter('period_sec').value
        self.resize_ratio = self.get_parameter('resize_ratio').value
        self.quality = int(self.get_parameter('jpeg_quality').value)

        # Connect to Spot. Reading images needs no lease and no power-on.
        sdk = bosdyn.client.create_standard_sdk('SpotCameraPublisher')
        self.robot = sdk.create_robot(hostname)
        self.robot.authenticate(
            self.get_parameter('username').value,
            self.get_parameter('password').value,
        )
        self.robot.time_sync.wait_for_sync()
        self.image_client = self.robot.ensure_client(ImageClient.default_service_name)

        # Warn early about any source name that this robot doesn't have.
        available = {s.name for s in self.image_client.list_image_sources()}
        missing = [s for s in self.sources if s not in available]
        if missing:
            self.get_logger().warn(
                f'Unknown image sources {missing}, skipping them. '
                f'Available: {sorted(available)}')
            self.sources = [s for s in self.sources if s in available]

        self.requests = [
            build_image_request(
                source,
                quality_percent=90,
                image_format=image_pb2.Image.FORMAT_JPEG,
            )
            for source in self.sources
        ]

        self.pubs = {
            source: self.create_publisher(
                CompressedImage, f'spot/camera/{source}/compressed', 10)
            for source in self.sources
        }

        self.create_timer(period, self.capture)
        self.get_logger().info(
            f'Publishing {len(self.sources)} cameras every {period}s '
            f'(resize {self.resize_ratio}, JPEG quality {self.quality})')

    def robot_to_ros_time(self, robot_ts):
        """Convert a robot-clock protobuf Timestamp to local ROS time."""
        try:
            skew = self.robot.time_sync.get_robot_clock_skew()
            nsec = (robot_ts.seconds * 10**9 + robot_ts.nanos) \
                - (skew.seconds * 10**9 + skew.nanos)
            return Time(nanoseconds=nsec).to_msg()
        except Exception:
            return self.get_clock().now().to_msg()

    def shrink(self, jpeg_bytes):
        """Decode, downscale and re-encode a JPEG. Returns None on failure."""
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if self.resize_ratio != 1.0:
            img = cv2.resize(img, None, fx=self.resize_ratio, fy=self.resize_ratio,
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else None

    def capture(self):
        try:
            responses = self.image_client.get_image(self.requests, timeout=0.9)
        except Exception as e:
            self.get_logger().error(f'Failed to get images: {e}',
                                    throttle_duration_sec=5.0)
            return

        for resp in responses:
            source = resp.source.name
            if resp.status != image_pb2.ImageResponse.STATUS_OK:
                self.get_logger().warn(
                    f'{source}: status {resp.status}', throttle_duration_sec=5.0)
                continue

            data = self.shrink(resp.shot.image.data)
            if data is None:
                self.get_logger().warn(f'{source}: could not decode image',
                                       throttle_duration_sec=5.0)
                continue

            msg = CompressedImage()
            msg.header.stamp = self.robot_to_ros_time(resp.shot.acquisition_time)
            msg.header.frame_id = resp.shot.frame_name_image_sensor or source
            msg.format = 'jpeg'
            msg.data = data
            self.pubs[source].publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SpotCameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
