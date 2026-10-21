"""Subscribe to /recording and plot the AudioMoth stream live.

Parameters:
    topic        topic to subscribe to (default 'recording')
    cutoff       high-pass cutoff in Hz, 0 disables the filter (default 20000)
    plot         'wave', 'spectrum' or 'both' (default 'spectrum')
    sample_rate  recorder sample rate in Hz (default 384000)
    window       seconds of history shown (default 1.0)
    refresh      plot updates per second (default 10.0)
"""

import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from matplotlib.animation import FuncAnimation
from rclpy.node import Node
from scipy.signal import butter, sosfilt, sosfilt_zi, spectrogram
from std_msgs.msg import Int16MultiArray
from p7_interfaces.msg import MicRecordings


PLOT_MODES = ('wave', 'spectrum', 'both')

F_MAX = 100_000          # highest frequency shown in the spectrogram [Hz]
NPERSEG = 4096           # spectrogram segment length
WAVE_BINS = 2000         # min/max bins used to draw the waveform envelope
DB_RANGE = 80            # dynamic range of the spectrogram colour scale [dB]


class LiveRecordingViewer(Node):
    """Receives blocks, high-pass filters them, and keeps the last `window` seconds."""

    def __init__(self):
        super().__init__('recording_viewer')

        self.declare_parameter('topic', 'recordings')
        self.declare_parameter('cutoff', 20000)
        self.declare_parameter('plot', 'spectrum')
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('window', 1.0)
        self.declare_parameter('refresh', 10.0)
        self.declare_parameter('mic_id_to_show', "mic0")

        self.TOPIC = str(self.get_parameter('topic').value)
        self.CUTOFF = float(self.get_parameter('cutoff').value)
        self.PLOT = str(self.get_parameter('plot').value).lower()
        self.SAMPLE_RATE = int(self.get_parameter('sample_rate').value)
        self.WINDOW = float(self.get_parameter('window').value)
        self.REFRESH = float(self.get_parameter('refresh').value)
        self.MIC_ID_TO_SHOW = str(self.get_parameter('mic_id_to_show').value)

        if self.PLOT not in PLOT_MODES:
            self.get_logger().warn(
                f"Unknown plot mode '{self.PLOT}', "
                f"expected one of {PLOT_MODES}. Using 'spectrum'."
            )
            self.PLOT = 'spectrum'

        # Streaming high-pass filter: sosfilt with carried-over state, so
        # block boundaries don't produce clicks (sosfiltfilt can't stream)
        if self.CUTOFF > 0:
            self._sos = butter(4, self.CUTOFF, btype='highpass',
                               fs=self.SAMPLE_RATE, output='sos')
        else:
            self._sos = None
        self._zi = None

        # Circular buffer holding the last WINDOW seconds
        self._buf = np.zeros(max(1, int(self.WINDOW * self.SAMPLE_RATE)))
        self._idx = 0                 # next write position
        self._received = 0            # total samples received
        self._lock = threading.Lock() # callback thread vs. plot thread

        self.create_subscription(
            MicRecordings, self.TOPIC, self.recording_callback, 10)
        self.get_logger().info(f"Listening on '{self.TOPIC}'")

    def recording_callback(self, msg):
        for mic in msg.recordings:
            #self.get_logger().info(f"Checking mic {self.MIC_ID_TO_SHOW}")
            if mic.mic_id == self.MIC_ID_TO_SHOW:
                #self.get_logger().info(f'hell yeah {self.MIC_ID_TO_SHOW}')
                block = np.asarray(mic.data, dtype=np.float64)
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
                break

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


class LivePlot:
    """Matplotlib figure that redraws from the node's buffer on a timer."""

    def __init__(self, node):
        self.node = node
        mode = node.PLOT
        n_cols = 2 if mode == 'both' else 1

        self.fig, axes = plt.subplots(
            1, n_cols,
            figsize=(7 * n_cols, 4),
            squeeze=False,
            layout='constrained'
        )
        axes = axes[0]

        self.wave_ax = self.wave_line = None
        self.spec_img = None
        col = 0

        if mode in ('wave', 'both'):
            ax = axes[col]
            col += 1
            self.wave_line, = ax.plot([], [], linewidth=0.5)
            ax.set_xlim(-node.WINDOW, 0)
            ax.set_ylim(-1, 1)
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Amplitude')
            ax.set_title('Waveform')
            ax.grid(True)
            self.wave_ax = ax

        if mode in ('spectrum', 'both'):
            ax = axes[col]
            f_top = min(F_MAX, node.SAMPLE_RATE / 2)
            self.spec_img = ax.imshow(
                np.zeros((2, 2)),
                origin='lower',
                aspect='auto',
                extent=(-node.WINDOW, 0, 0, f_top / 1000),
                interpolation='nearest',
            )
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Frequency [kHz]')
            ax.set_title('Spectrogram')
            ax.set_yticks(np.arange(0, f_top / 1000 + 1, 20))
            self.fig.colorbar(self.spec_img, ax=ax, label='Power [dB]')

        self._last_count = 0
        self._last_time = time.monotonic()
        self._rate = 0.0
        self._set_title()

    def _set_title(self):
        nominal = self.node.SAMPLE_RATE
        pct = 100 * self._rate / nominal if nominal else 0
        self.fig.suptitle(
            f"AudioMoth live — '{self.node.TOPIC}'   "
            f"receiving {self._rate / 1000:.0f} kS/s ({pct:.0f}% of {nominal / 1000:.0f} kS/s)"
        )

    def update(self, _frame):
        data, received = self.node.snapshot()

        # Received sample rate, updated about once per second
        now = time.monotonic()
        if now - self._last_time >= 1.0:
            self._rate = (received - self._last_count) / (now - self._last_time)
            self._last_count, self._last_time = received, now
            self._set_title()

        if self.wave_line is not None:
            self._update_wave(data)
        if self.spec_img is not None:
            self._update_spectrum(data)

    def _update_wave(self, data):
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
        self.wave_line.set_data(t, y)

        peak = max(np.abs(y).max(), 1.0)
        self.wave_ax.set_ylim(-1.1 * peak, 1.1 * peak)

    def _update_spectrum(self, data):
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

        self.spec_img.set_data(Sxx_db)
        top = Sxx_db.max()
        self.spec_img.set_clim(top - DB_RANGE, top)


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