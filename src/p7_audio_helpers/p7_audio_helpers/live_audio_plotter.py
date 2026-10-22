"""Subscribe to /recordings and plot the AudioMoth stream(s) live.

Parameters:
    topic           topic to subscribe to (default 'recordings')
    cutoff          high-pass cutoff in Hz, 0 disables the filter (default 20000)
    plot            'wave', 'spectrum' or 'both' (default 'spectrum')
    sample_rate     recorder sample rate in Hz (default 384000)
    window          seconds of history shown (default 1.0)
    refresh         plot updates per second (default 10.0)
    mic_id_to_show  mic id to plot, or 'all' for every mic in mic_ids of the
                    config file, one row per mic (default 'mic0')
    config          mics yaml used when mic_id_to_show is 'all'
                    (default <workspace>/config/mics.yaml)
"""

import os
import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from matplotlib.animation import FuncAnimation
from rclpy.node import Node
from scipy.signal import butter, sosfilt, sosfilt_zi, spectrogram
from p7_interfaces.msg import MicRecordings


PLOT_MODES = ('wave', 'spectrum', 'both')

F_MAX = 100_000          # highest frequency shown in the spectrogram [Hz]
NPERSEG = 4096           # spectrogram segment length
WAVE_BINS = 2000         # min/max bins used to draw the waveform envelope
DB_RANGE = 80            # dynamic range of the spectrogram colour scale [dB]


def default_config_path():
    # <ws>/install/p7_audio_helpers/share/p7_audio_helpers -> <ws>
    share_dir = get_package_share_directory('p7_audio_helpers')
    workspace = os.path.abspath(os.path.join(share_dir, '..', '..', '..', '..'))
    return os.path.join(workspace, 'config', 'mics.yaml')


class MicBuffer:
    """High-pass filters one mic's blocks and keeps the last `size` samples."""

    def __init__(self, size, sos):
        # Streaming high-pass filter: sosfilt with carried-over state, so
        # block boundaries don't produce clicks (sosfiltfilt can't stream)
        self._sos = sos
        self._zi = None

        # Circular buffer holding the last WINDOW seconds
        self._buf = np.zeros(max(1, size))
        self._idx = 0                 # next write position
        self._received = 0            # total samples received
        self._lock = threading.Lock() # callback thread vs. plot thread

    def push(self, block):
        if block.size == 0:
            return

        if self._sos is not None:
            if self._zi is None:
                # Start the filter settled at the first sample to avoid a startup spike
                self._zi = sosfilt_zi(self._sos) * block[0]
            block, self._zi = sosfilt(self._sos, block, zi=self._zi)

        with self._lock:
            self._write(block)
            self._received += block.size

    def _write(self, block):
        n = self._buf.size
        if block.size >= n:
            self._buf[:] = block[-n:]
            self._idx = 0
            return
        end = self._idx + block.size
        if end <= n:
            self._buf[self._idx:end] = block
        else:
            first = n - self._idx
            self._buf[self._idx:] = block[:first]
            self._buf[:end - n] = block[first:]
        self._idx = end % n

    def snapshot(self):
        """Copy of the window, oldest sample first, and the total sample count."""
        with self._lock:
            data = np.concatenate((self._buf[self._idx:], self._buf[:self._idx]))
            return data, self._received


class LiveRecordingViewer(Node):
    """Receives MicRecordings and keeps a MicBuffer for each mic being shown."""

    def __init__(self):
        super().__init__('recording_viewer')

        self.declare_parameter('topic', 'recordings')
        self.declare_parameter('cutoff', 20000)
        self.declare_parameter('plot', 'spectrum')
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('window', 1.0)
        self.declare_parameter('refresh', 10.0)
        self.declare_parameter('mic_id_to_show', "mic0")
        self.declare_parameter('config', '')

        self.TOPIC = str(self.get_parameter('topic').value)
        self.CUTOFF = float(self.get_parameter('cutoff').value)
        self.PLOT = str(self.get_parameter('plot').value).lower()
        self.SAMPLE_RATE = int(self.get_parameter('sample_rate').value)
        self.WINDOW = float(self.get_parameter('window').value)
        self.REFRESH = float(self.get_parameter('refresh').value)
        self.MIC_ID_TO_SHOW = str(self.get_parameter('mic_id_to_show').value)
        self.CONFIG = str(self.get_parameter('config').value) or default_config_path()

        if self.PLOT not in PLOT_MODES:
            self.get_logger().warn(
                f"Unknown plot mode '{self.PLOT}', "
                f"expected one of {PLOT_MODES}. Using 'spectrum'."
            )
            self.PLOT = 'spectrum'

        if self.MIC_ID_TO_SHOW.lower() == 'all':
            self.MIC_IDS = self._load_mic_ids(self.CONFIG)
        else:
            self.MIC_IDS = [self.MIC_ID_TO_SHOW]

        if self.CUTOFF > 0:
            sos = butter(4, self.CUTOFF, btype='highpass',
                         fs=self.SAMPLE_RATE, output='sos')
        else:
            sos = None
        size = int(self.WINDOW * self.SAMPLE_RATE)
        self._buffers = {mic_id: MicBuffer(size, sos) for mic_id in self.MIC_IDS}

        self.create_subscription(
            MicRecordings, self.TOPIC, self.recording_callback, 10)
        self.get_logger().info(
            f"Listening on '{self.TOPIC}' for {', '.join(self.MIC_IDS)}")

    def _load_mic_ids(self, path):
        with open(path) as f:
            config = yaml.safe_load(f)
        mic_ids = config['recorder']['ros__parameters']['mic_ids']
        if not mic_ids:
            raise RuntimeError(f"'mic_ids' is empty in {path}")
        self.get_logger().info(f"Loaded mic_ids {mic_ids} from {path}")
        return [str(mic_id) for mic_id in mic_ids]

    def recording_callback(self, msg):
        for mic in msg.recordings:
            buf = self._buffers.get(mic.mic_id)
            if buf is not None:
                buf.push(np.asarray(mic.data, dtype=np.float64))

    def snapshot(self, mic_id):
        return self._buffers[mic_id].snapshot()


class LivePlot:
    """Matplotlib figure, one row per mic, redrawn from the node's buffers on a timer."""

    def __init__(self, node):
        self.node = node
        mode = node.PLOT
        n_cols = 2 if mode == 'both' else 1
        n_rows = len(node.MIC_IDS)

        self.fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(7 * n_cols, 4 if n_rows == 1 else 2.5 * n_rows),
            squeeze=False,
            layout='constrained'
        )

        self.rows = [self._make_row(mic_id, row_axes)
                     for mic_id, row_axes in zip(node.MIC_IDS, axes)]
        self.fig.suptitle(f"AudioMoth live — '{node.TOPIC}'")

    def _make_row(self, mic_id, axes):
        node = self.node
        mode = node.PLOT
        row = {
            'mic_id': mic_id,
            'axes': [],
            'wave_ax': None,
            'wave_line': None,
            'spec_img': None,
            'last_count': 0,
            'last_time': time.monotonic(),
            'rate': 0.0,
        }
        col = 0

        if mode in ('wave', 'both'):
            ax = axes[col]
            col += 1
            row['wave_line'], = ax.plot([], [], linewidth=0.5)
            ax.set_xlim(-node.WINDOW, 0)
            ax.set_ylim(-1, 1)
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Amplitude')
            ax.grid(True)
            row['wave_ax'] = ax
            row['axes'].append((ax, 'Waveform'))

        if mode in ('spectrum', 'both'):
            ax = axes[col]
            f_top = min(F_MAX, node.SAMPLE_RATE / 2)
            row['spec_img'] = ax.imshow(
                np.zeros((2, 2)),
                origin='lower',
                aspect='auto',
                extent=(-node.WINDOW, 0, 0, f_top / 1000),
                interpolation='nearest',
            )
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Frequency [kHz]')
            ax.set_yticks(np.arange(0, f_top / 1000 + 1, 20))
            self.fig.colorbar(row['spec_img'], ax=ax, label='Power [dB]')
            row['axes'].append((ax, 'Spectrogram'))

        self._set_titles(row)
        return row

    def _set_titles(self, row):
        nominal = self.node.SAMPLE_RATE
        pct = 100 * row['rate'] / nominal if nominal else 0
        status = (f"receiving {row['rate'] / 1000:.0f} kS/s "
                  f"({pct:.0f}% of {nominal / 1000:.0f} kS/s)")
        for ax, name in row['axes']:
            ax.set_title(f"{row['mic_id']} {name} — {status}", fontsize='medium')

    def update(self, _frame):
        now = time.monotonic()
        for row in self.rows:
            data, received = self.node.snapshot(row['mic_id'])

            # Received sample rate, updated about once per second
            if now - row['last_time'] >= 1.0:
                row['rate'] = (received - row['last_count']) / (now - row['last_time'])
                row['last_count'], row['last_time'] = received, now
                self._set_titles(row)

            if row['wave_line'] is not None:
                self._update_wave(row, data)
            if row['spec_img'] is not None:
                self._update_spectrum(row, data)

    def _update_wave(self, row, data):
        window = self.node.WINDOW
        if data.size >= 2 * WAVE_BINS:
            # Min/max envelope: drawing every sample at 384 kHz is too slow,
            # and plain decimation would hide the ultrasonic content
            usable = data.size // WAVE_BINS * WAVE_BINS
            chunks = data[data.size - usable:].reshape(WAVE_BINS, -1)
            y = np.empty(2 * WAVE_BINS)
            y[0::2] = chunks.min(axis=1)
            y[1::2] = chunks.max(axis=1)
        else:
            y = data
        t = np.linspace(-window, 0, y.size)
        row['wave_line'].set_data(t, y)

        peak = max(np.abs(y).max(), 1.0)
        row['wave_ax'].set_ylim(-1.1 * peak, 1.1 * peak)

    def _update_spectrum(self, row, data):
        if data.size < NPERSEG:
            return
        frequencies, _times, Sxx = spectrogram(
            data,
            fs=self.node.SAMPLE_RATE,
            window='hann',
            nperseg=NPERSEG,
            noverlap=NPERSEG // 2,
        )
        keep = frequencies <= F_MAX
        Sxx_db = 10 * np.log10(Sxx[keep] + 1e-12)

        row['spec_img'].set_data(Sxx_db)
        top = Sxx_db.max()
        row['spec_img'].set_clim(top - DB_RANGE, top)


def main(args=None):
    rclpy.init(args=args)
    node = LiveRecordingViewer()

    # ROS callbacks run in a background thread; matplotlib owns the main thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        live = LivePlot(node)
        anim = FuncAnimation(          # keep a reference or it gets garbage-collected
            live.fig, live.update,
            interval=1000 / node.REFRESH,
            cache_frame_data=False,
        )
        plt.show()                     # blocks until the window is closed
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()           # makes rclpy.spin return
        spin_thread.join(timeout=1.0)
        node.destroy_node()


if __name__ == '__main__':
    main()
