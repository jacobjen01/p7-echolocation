# Chattet node til at visualisere data under udvikling

import rclpy
from rclpy.node import Node

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

from p7_interfaces.srv import GetRecording


class RecordingClient(Node):

    def __init__(self):
        super().__init__('recording_client')

        self.declare_parameter('cutoff', 20000)

        self.CUTOFF = self.get_parameter('cutoff').value

        self.client = self.create_client(
            GetRecording,
            'get_recording'
        )

        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(
                'Waiting for /get_recording service...'
            )

        self.get_logger().info('Connected to /get_recording')

    def get_recording(self):
        request = GetRecording.Request()

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(self, future)

        if future.result() is None:
            self.get_logger().error('Service call failed')
            return None

        return future.result().recording.data


def main(args=None):
    rclpy.init(args=args)

    node = RecordingClient()

    samples = node.get_recording()

    if samples is not None:
        samples = np.asarray(samples, dtype=np.int16)

        node.get_logger().info(
            f'Received {len(samples)} samples\n {samples}'
        )

        # Your microphone sample rate
        sample_rate = 384000

        # Højpasfilter
        sos = butter(
            4,
            node.CUTOFF,
            btype='highpass',
            fs=sample_rate,
            output='sos'
        )

        filtered = sosfiltfilt(sos, samples)

        # Time axis in seconds
        time = np.arange(len(samples)) / sample_rate

        plt.figure(figsize=(12, 5))

        plt.plot(time, filtered)

        plt.xlabel('Time [s]')
        plt.ylabel('Amplitude')
        plt.title('AudioMoth Recording')

        plt.grid(True)
        plt.tight_layout()

        plt.show()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
