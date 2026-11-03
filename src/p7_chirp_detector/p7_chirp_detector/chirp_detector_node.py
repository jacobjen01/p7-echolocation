"""ROS 2 node that detects the ultrasonic chirp in the microphone stream."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from collections import deque
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory
import time
from rclpy.time import Time
from p7_interfaces.msg import MicRecordings, PingDetection

from p7_interfaces.msg import MicRecordings
from p7_chirp_detector.detector import apply_bandpass, design_bandpass, envelope, find_pings, matched_filter, compute_threshold


class MicState:
    """Everything the detector remembers for one mic between messages."""

    def __init__(self, buffer_blocks):
        self.zi = None                              # filter memory
        self.buffer = deque(maxlen=buffer_blocks)   # the last filtered blocks
        self.last_ping = None                       # absolute index of the last reported ping
        self.next_sample = None                     # the first_sample we expect in the next block


class ChirpDetectorNode(Node):
    """Receive the audio blocks of all mics and (later) detect the chirp in each."""

    def __init__(self):
        super().__init__('chirp_detector')
        share_dir = get_package_share_directory('p7_chirp_detector')
        template_path = os.path.join(share_dir, 'templates', 'template.npy')
        self.template = np.load(template_path)
        self.get_logger().info(f'Loaded template {template_path} ({len(self.template)} samples)')
        self.subscription = self.create_subscription(
            MicRecordings, 'recordings', self.on_recordings, 10)
        self.ping_pub = self.create_publisher(PingDetection, 'ping_detections', 10)
        self.msg_count = 0
        self.log_every = 94     # about once per second (94 messages/s); use 1 when testing
        self.sample_rate = 384000
        self.edge = len(self.template) + int(0.002 * self.sample_rate)   # one search window
        self.hold_samples = int(0.5 * self.sample_rate)
        self.sos = design_bandpass(self.sample_rate, 20000, 70000, order=4)
        self.buffer_blocks = 8
        self.detect_every = 6
        self.worst_ms = 0.0
        self.mics = {}                    # mic_id -> MicState
        self.get_logger().info("Chirp detector started, listening on 'recordings'")

    def on_recordings(self, msg):
        """Handle one message: one block of samples from every mic."""
        start = time.perf_counter()
        self.msg_count += 1
        for i, mic in enumerate(msg.recordings):
            state = self.mics.get(mic.mic_id)
            if state is None:
                state = MicState(self.buffer_blocks)
                self.mics[mic.mic_id] = state

            # Check for gaps in the stream, and reset the filter if needed.
            if state.next_sample is not None and mic.first_sample != state.next_sample:
                gap = mic.first_sample - state.next_sample
                self.get_logger().warn(f"{mic.mic_id}: gap of {gap} samples, resetting")
                state.zi = None              # filter starts fresh
                state.buffer.clear()         # old blocks don't fit the new ones
                if gap < 0:                  # counter went BACKWARDS: the recorder restarted
                    state.last_ping = None
            state.next_sample = mic.first_sample + len(mic.data)

            # Filter with memory, and store in the buffer 
            mic_data = np.asarray(mic.data, dtype=np.float64)
            filtered, state.zi = apply_bandpass(self.sos, mic_data, state.zi)   # Bandpass filter.
            state.buffer.append(filtered)
            if len(state.buffer) < self.buffer_blocks:
                continue                              # wait until this mic's buffer is full
            if (self.msg_count + i) % self.detect_every != 0:
                continue

            # Signal processing part.
            buf = np.concatenate(state.buffer)
            cross_correlation = matched_filter(buf, self.template)
            envelope_output = envelope(cross_correlation)
            threshold = compute_threshold(envelope_output)
            # search only after the left edge (skip the leak at the start)
            pings = find_pings(envelope_output[self.edge:], self.sample_rate,
                               threshold, self.template)
            buffer_start = mic.first_sample + len(mic_data) - len(buf)
            for q in pings:
                p = self.edge + q                          # position in the whole envelope
                # right edge: the ping may be incomplete, wait for the next block
                if p >= len(envelope_output) - self.edge:
                    continue
                # absolute index in this mic's stream
                index = buffer_start + p
                # already reported? (the same ping seen again)
                if state.last_ping is not None and index < state.last_ping + self.hold_samples:
                    continue
                state.last_ping = index
                detection = PingDetection()
                # time stamp: the ping happened (first_sample - index) samples BEFORE the newest block
                offset_ns = int((index - mic.first_sample) / self.sample_rate * 1e9)
                stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds + offset_ns
                detection.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
                detection.mic_id = mic.mic_id
                detection.sample_index = int(index)
                detection.sample_rate = self.sample_rate
                self.ping_pub.publish(detection)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.worst_ms = max(self.worst_ms, elapsed_ms)
        # if self.msg_count % self.log_every != 0:
        #     return
        # self.get_logger().info(f"Computational time: {self.worst_ms:.2f}")
        self.worst_ms = 0.0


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