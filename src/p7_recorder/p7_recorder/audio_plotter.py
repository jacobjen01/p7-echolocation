import rclpy
from rclpy.node import Node

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, spectrogram

from p7_interfaces.srv import GetRecording


PLOT_MODES = ('wave', 'spectrum', 'both')


class RecordingClient(Node):

    def __init__(self):
        super().__init__('recording_client')

        self.declare_parameter('cutoff', 20000)
        self.declare_parameter('plot', 'spectrum')
        self.declare_parameter('play_sound', True)

        self.CUTOFF = self.get_parameter('cutoff').value
        self.PLOT = str(self.get_parameter('plot').value).lower()
        self.PLAY_SOUND = self.get_parameter('play_sound').value

        if self.PLOT not in PLOT_MODES:
            self.get_logger().warn(
                f"Unknown plot mode '{self.PLOT}', "
                f"expected one of {PLOT_MODES}. Using 'spectrum'."
            )
            self.PLOT = 'spectrum'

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
        self.get_logger().info("Calling service")

        request = GetRecording.Request()
        request.play_sound = self.PLAY_SOUND

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(self, future)

        if future.result() is None:
            self.get_logger().error('Service call failed')
            return None

        self.get_logger().info("Response received")

        return future.result().recording.data


def plot_wave(ax, filtered, sample_rate):
    time = np.arange(len(filtered)) / sample_rate

    ax.plot(time, filtered)

    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Amplitude')
    ax.set_title('AudioMoth Recording')
    ax.grid(True)


def plot_spectrum(ax, filtered, sample_rate):
    frequencies, times, Sxx = spectrogram(
        filtered,
        fs=sample_rate,
        window='hann',
        nperseg=4096,
        noverlap=3072
    )

    # Convert to dB
    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    mesh = ax.pcolormesh(
        times,
        frequencies / 1000,
        Sxx_db,
        shading='gouraud'
    )

    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Frequency [kHz]')
    ax.set_title('Chirp Spectrogram')

    # Show 0-100 kHz, mark every 10 kHz
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))

    ax.figure.colorbar(mesh, ax=ax, label='Power [dB]')


def main(args=None):
    rclpy.init(args=args)

    node = RecordingClient()

    samples = node.get_recording()

    if samples is not None:

        samples = np.asarray(samples, dtype=np.float64)

        node.get_logger().info(
            f'Received {len(samples)} samples'
        )

        # Sample rate
        sample_rate = 384000

        # High-pass filter
        sos = butter(
            4,
            node.CUTOFF,
            btype='highpass',
            fs=sample_rate,
            output='sos'
        )

        filtered = sosfiltfilt(sos, samples)

        if node.PLOT == 'both':
            # constrained layout keeps the two time axes aligned
            # even though only the spectrogram has a colorbar
            fig, (ax_wave, ax_spec) = plt.subplots(
                2, 1,
                figsize=(12, 9),
                sharex=True,
                layout='constrained'
            )
            plot_wave(ax_wave, filtered, sample_rate)
            plot_spectrum(ax_spec, filtered, sample_rate)
            ax_wave.set_xlabel('')
        else:
            fig, ax = plt.subplots(
                figsize=(12, 6),
                layout='constrained'
            )
            if node.PLOT == 'wave':
                plot_wave(ax, filtered, sample_rate)
            else:
                plot_spectrum(ax, filtered, sample_rate)

        plt.show()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()