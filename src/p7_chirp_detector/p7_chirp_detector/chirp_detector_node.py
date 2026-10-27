"""ROS 2 node that detects the ultrasonic chirp in the microphone stream."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from collections import deque
import numpy as np

from p7_interfaces.msg import MicRecordings
from p7_chirp_detector.detector import apply_bandpass, design_bandpass


class MicState:
    """Everything the detector remembers for one mic between messages."""

    def __init__(self, buffer_blocks):
        self.zi = None                              # filter memory
        self.buffer = deque(maxlen=buffer_blocks)   # the last filtered blocks


class ChirpDetectorNode(Node):
    """Receive the audio blocks of all mics and (later) detect the chirp in each."""

    def __init__(self):
        super().__init__('chirp_detector')
        self.subscription = self.create_subscription(
            MicRecordings, 'recordings', self.on_recordings, 10)
        self.msg_count = 0
        self.log_every = 5     # about once per second (94 messages/s); use 1 when testing
        self.sample_rate = 384000
        self.sos = design_bandpass(self.sample_rate, 20000, 70000, order=4)
        self.buffer_blocks = 8
        self.mics = {}                    # mic_id -> MicState
        self.get_logger().info("Chirp detector started, listening on 'recordings'")

    def on_recordings(self, msg):
        """Handle one message: one block of samples from every mic."""
        self.msg_count += 1
        for mic in msg.recordings:
            state = self.mics.get(mic.mic_id)
            if state is None:
                state = MicState(self.buffer_blocks)
                self.mics[mic.mic_id] = state
            mic_data = np.asarray(mic.data, dtype=np.float64)
            filtered, state.zi = apply_bandpass(self.sos, mic_data, state.zi)
            state.buffer.append(filtered)
        if self.msg_count % self.log_every != 0:
            return
        for mic_id, state in self.mics.items():
            self.get_logger().info(
                f"Mic {mic_id}: "
                f"{len(state.buffer)}/{self.buffer_blocks} blocks buffered"
            )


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