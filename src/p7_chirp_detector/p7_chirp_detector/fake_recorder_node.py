"""Fake recorder: plays a WAV file on /recordings like the real recorder (testing without hardware)."""

import array

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy.io import wavfile

from p7_interfaces.msg import MicRecording, MicRecordings


class FakeRecorder(Node):
    """Publish a mono WAV file block by block as MicRecordings, with the same data for every mic id."""

    def __init__(self):
        super().__init__('fake_recorder')
        self.declare_parameter('wav_file', '')
        self.declare_parameter('mic_ids', ['mic0', 'mic1', 'mic2', 'mic3', 'mic4', 'mic5', 'mic6'])
        self.declare_parameter('block_size', 4096)

        wav_file = self.get_parameter('wav_file').value
        if not wav_file:
            raise RuntimeError('Set the WAV file: --ros-args -p wav_file:=/path/to/file.wav')
        self.mic_ids = list(self.get_parameter('mic_ids').value)
        self.block_size = self.get_parameter('block_size').value

        self.sample_rate, audio = wavfile.read(wav_file)
        self.audio = audio.astype(np.int16)
        self.position = 0                  # index of the next sample to send (= first_sample)

        self.publisher = self.create_publisher(MicRecordings, 'recordings', 10)
        period = self.block_size / self.sample_rate          # 4096 / 384000 s = 10.7 ms
        self.timer = self.create_timer(period, self.on_timer)
        self.get_logger().info(
            f'Playing {wav_file} ({len(self.audio) / self.sample_rate:.1f} s) '
            f'as {len(self.mic_ids)} mics')

    def on_timer(self):
        """Publish the next block, like one round of the real recorder."""
        if self.position >= len(self.audio):
            self.get_logger().info('End of file reached, stopping')
            self.timer.cancel()
            return

        block = self.audio[self.position:self.position + self.block_size]
        data = array.array('h', block.tobytes())       # fast copy into the message's int16 format

        msg = MicRecordings()
        msg.header.stamp = self.get_clock().now().to_msg()
        for mic_id in self.mic_ids:
            rec = MicRecording()
            rec.mic_id = mic_id
            rec.serial = 'fake'
            rec.first_sample = self.position
            rec.data = data
            msg.recordings.append(rec)

        self.publisher.publish(msg)
        self.position += len(block)


def main(args=None):
    rclpy.init(args=args)
    node = FakeRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()