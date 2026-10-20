"""Call /get_recording once and plot every microphone's recording.

Parameters:
    cutoff       high-pass cutoff in Hz (default 20000)
    plot         'wave', 'spectrum' or 'both' (default 'spectrum')
    play_sound   trigger the chirp (default True)
    sample_rate  recorder sample rate in Hz (default 384000)
    timeout      seconds to wait for the response (default 5.0)
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.signal import butter, sosfiltfilt, spectrogram

from p7_interfaces.srv import GetRecording


PLOT_MODES = ('wave', 'spectrum', 'both')


class RecordingClient(Node):

    def __init__(self):
        super().__init__('recording_client')

        self.declare_parameter('cutoff', 20000)
        self.declare_parameter('plot', 'spectrum')
        self.declare_parameter('play_sound', True)
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('timeout', 5.0)

        self.CUTOFF = float(self.get_parameter('cutoff').value)
        self.PLOT = str(self.get_parameter('plot').value).lower()
        self.PLAY_SOUND = bool(self.get_parameter('play_sound').value)
        self.SAMPLE_RATE = int(self.get_parameter('sample_rate').value)
        self.TIMEOUT = float(self.get_parameter('timeout').value)

        if self.PLOT not in PLOT_MODES:
            self.get_logger().warn(
                f"Unknown plot mode '{self.PLOT}', "
                f"expected one of {PLOT_MODES}. Using 'spectrum'."
            )
            self.PLOT = 'spectrum'

        self.client = self.create_client(GetRecording, 'get_recording')

    def get_recordings(self):
        """Call the service once. Returns the list of MicRecording, or None."""
        while not self.client.wait_for_service(timeout_sec=1.0):
            if not rclpy.ok():
                return None
            self.get_logger().info('Waiting for /get_recording service...')

        request = GetRecording.Request()
        request.play_sound = self.PLAY_SOUND

        self.get_logger().info('Calling service')
        start = time.monotonic()

        # Fine here: we're in main, not inside a callback, so nothing else is spinning
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.TIMEOUT)

        elapsed = time.monotonic() - start

        if not future.done():
            self.get_logger().error(f'No response after {self.TIMEOUT:.1f} s')
            return None
        if future.result() is None:
            self.get_logger().error('Service call failed')
            return None

        self.get_logger().info(f'Service call took {elapsed * 1000:.1f} ms')
        return future.result().recordings


def plot_wave(ax, filtered, sample_rate, title):
    t = np.arange(len(filtered)) / sample_rate
    ax.plot(t, filtered, linewidth=0.5)
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.grid(True)


def plot_spectrum(ax, filtered, sample_rate, title):
    frequencies, times, Sxx = spectrogram(
        filtered,
        fs=sample_rate,
        window='hann',
        nperseg=4096,
        noverlap=3072
    )

    # Convert to dB
    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    mesh = ax.pcolormesh(times, frequencies / 1000, Sxx_db, shading='gouraud')

    ax.set_ylabel('Frequency [kHz]')
    ax.set_title(title)

    # Show 0-100 kHz, mark every 10 kHz
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))

    ax.figure.colorbar(mesh, ax=ax, label='Power [dB]')


def plot_recordings(recordings, filtered_list, mode, sample_rate):
    """One row per mic; with mode 'both', wave on the left and spectrogram on the right."""
    n_rows = len(recordings)
    n_cols = 2 if mode == 'both' else 1

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7 * n_cols, 2.5 * n_rows + 1),
        sharex=True,
        squeeze=False,          # always a 2D array, even for 1 mic
        layout='constrained'
    )

    for row, (rec, filtered) in enumerate(zip(recordings, filtered_list)):
        title = f'{rec.mic_id} ({rec.serial})'
        col = 0
        if mode in ('wave', 'both'):
            plot_wave(axes[row, col], filtered, sample_rate, title)
            col += 1
        if mode in ('spectrum', 'both'):
            plot_spectrum(axes[row, col], filtered, sample_rate, title)

    for ax in axes[-1, :]:
        ax.set_xlabel('Time [s]')

    fig.suptitle('AudioMoth recordings')
    plt.show()


def main(args=None):
    rclpy.init(args=args)
    node = RecordingClient()

    try:
        recordings = node.get_recordings()
        if not recordings:
            node.get_logger().error('No recordings received')
            return

        # High-pass filter, same for every mic
        sos = butter(4, node.CUTOFF, btype='highpass',
                     fs=node.SAMPLE_RATE, output='sos')

        plotted, filtered_list = [], []
        for rec in recordings:
            samples = np.asarray(rec.data, dtype=np.float64)
            node.get_logger().info(f'{rec.mic_id}: {len(samples)} samples')

            try:
                filtered = sosfiltfilt(sos, samples)
            except ValueError as exc:   # empty or too short to filter
                node.get_logger().error(f'{rec.mic_id}: skipped, {exc}')
                continue

            plotted.append(rec)
            filtered_list.append(filtered)

        if plotted:
            plot_recordings(plotted, filtered_list, node.PLOT, node.SAMPLE_RATE)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()