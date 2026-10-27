"""ROS 2 node that detects the ultrasonic chirp in the microphone stream."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from p7_interfaces.msg import MicRecordings


class ChirpDetectorNode(Node):
    """Receive the audio blocks of all mics and (later) detect the chirp in each."""

    def __init__(self):
        super().__init__('chirp_detector')
        self.subscription = self.create_subscription(
            MicRecordings, 'recordings', self.on_recordings, 10)
        self.msg_count = 0
        self.log_every = 1     # about once per second (94 messages/s); use 1 when testing
        self.get_logger().info("Chirp detector started, listening on 'recordings'")

    def on_recordings(self, msg):
        """Handle one message: one block of samples from every mic."""
        self.msg_count += 1
        if self.msg_count % self.log_every != 0:
            return
        for mic in msg.recordings:
            self.get_logger().info(
                f"{mic.mic_id}: first_sample={mic.first_sample}, samples={len(mic.data)}")


def main(args=None):
    rclpy.init(args=args)
    node = ChirpDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()