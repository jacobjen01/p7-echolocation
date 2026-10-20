import os

from ament_index_python.packages import get_package_share_directory
from p7_chirp_detector.detect import detect_chirp, Template
from p7_interfaces.msg import ChirpDetection
from p7_interfaces.srv import GetRecording
import rclpy
from rclpy.node import Node


class ChirpDetector(Node):
    def __init__(self):
        super().__init__('chirp_detector')

        # Parameters, set in config/chirp_detector.yaml
        self.declare_parameter('period_s', 1.0)
        self.declare_parameter('play_sound', True)
        self.declare_parameter('template', '')
        self.declare_parameter('threshold_db', 20.0)
        self.declare_parameter('search_ms', 6.0)
        self.declare_parameter('min_match', 0.2)

        self.PERIOD = self.get_parameter('period_s').value
        self.PLAY_SOUND = self.get_parameter('play_sound').value
        self.THRESHOLD_DB = self.get_parameter('threshold_db').value
        self.SEARCH_MS = self.get_parameter('search_ms').value
        self.MIN_MATCH = self.get_parameter('min_match').value

        # Template: "" = the one installed with this package
        template_path = self.get_parameter('template').value
        if not template_path:
            template_path = os.path.join(get_package_share_directory('p7_chirp_detector'),
                                         'templates', 'ping_template_v1.npz')
        self.template = Template(template_path)

        self.client = self.create_client(GetRecording, 'get_recording')
        self.detection_pub = self.create_publisher(ChirpDetection, 'chirp_detection', 10)

        # Call get_recording every PERIOD seconds. Skip a tick if the last call isn't answered yet
        self.waiting = False
        self.timer = self.create_timer(self.PERIOD, self.timer_callback)

        self.get_logger().info(f'Chirp detector ready, template {template_path}')

    def timer_callback(self):
        if self.waiting:
            return
        if not self.client.service_is_ready():
            self.get_logger().warn('get_recording not available, is the recorder running?',
                                   throttle_duration_sec=5.0)
            return

        request = GetRecording.Request()
        request.play_sound = self.PLAY_SOUND
        self.stamp = self.get_clock().now().to_msg()
        self.waiting = True

        # Async, so the node doesn't block while the recorder records
        future = self.client.call_async(request)
        future.add_done_callback(self.response_callback)

    def response_callback(self, future):
        self.waiting = False
        response = future.result()
        if response is None:
            self.get_logger().error('get_recording failed')
            return

        for recording in response.recordings:
            result = detect_chirp(recording.data, self.template, self.THRESHOLD_DB,
                                  self.SEARCH_MS, self.MIN_MATCH)

            msg = ChirpDetection()
            msg.header.stamp = self.stamp
            msg.header.frame_id = recording.mic_id
            msg.mic_id = recording.mic_id
            if result is None:
                msg.found = False
                self.get_logger().warn(f'{recording.mic_id}: no chirp found')
            else:
                msg.found = True
                msg.onset_sample = float(result['onset'])
                msg.delay_s = msg.onset_sample / self.template.sample_rate
                msg.snr_db = float(result['snr_db'])
                msg.match = float(result['match'])
                self.get_logger().info(
                    f'{recording.mic_id}: chirp after {msg.delay_s * 1000:.3f} ms, '
                    f'SNR {msg.snr_db:.1f} dB, match {msg.match:.2f}')
            self.detection_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ChirpDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
