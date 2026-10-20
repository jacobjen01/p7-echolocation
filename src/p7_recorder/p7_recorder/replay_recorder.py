"""
Replay WAV files as if they were live microphones (no hardware needed).

Offers the same get_audio service (GetAudio) as multi_recorder, using the
same ring buffer and service code, so the chirp detector cannot tell the
difference. A thread feeds one block per mic every block_size / sample_rate
seconds, like the AudioMoth driver does.

Parameters (all optional):
  mic_ids                 names of the simulated mics, e.g. ["mic0", "mic1"]
  wav_files               one WAV per mic, or a single WAV used for every mic
  sample_rate             expected sample rate of the WAVs (Hz)
  block_size              samples per block (like the real driver)
  buffer_seconds          ring buffer length per mic
  max_samples             GetAudio default cap per mic per call
  start_on_first_request  wait for the first get_audio call before starting, so
                          stream index 0 = WAV sample 0 (results then match the
                          offline Python detector exactly)
  loop                    start the WAVs again at the end (stream index keeps growing)
  rate                    1.0 = real time, 2.0 = twice as fast, ...
  delays_ms               per mic: extra silence before the WAV, to simulate
                          different arrival times (empty = none)
  stamp_jitter_ms         random error added to block timestamps (tests the clock fit)
"""

import threading
import time

import numpy as np
from p7_interfaces.srv import GetAudio
from p7_recorder.audio_buffer import AudioBuffer
from p7_recorder.audio_service import handle_get_audio
import rclpy
from rclpy.node import Node
from scipy.io import wavfile


class WavSource:
    """Read one mic's WAV as int16, with optional leading silence."""

    def __init__(self, path, delay_samples, sample_rate):
        fs, data = wavfile.read(path, mmap=True)
        if fs != sample_rate:
            raise ValueError(f'{path}: sample rate {fs} Hz, expected {sample_rate} Hz')
        if data.ndim == 2:
            data = data[:, 0]
        if data.dtype == np.int16:
            self.data = data
        elif data.dtype.kind == 'f':
            self.data = np.clip(np.round(np.asarray(data) * 32768.0), -32768, 32767)
            self.data = self.data.astype(np.int16)
        else:
            raise ValueError(f'{path}: unsupported sample format {data.dtype}')
        self.delay = int(delay_samples)
        self.length = self.delay + len(self.data)

    def read(self, start, n, loop):
        """Return samples [start, start + n) of the (delayed) file; zeros where there is none."""
        idx = np.arange(start, start + n)
        if loop:
            idx %= self.length
        k = idx - self.delay
        ok = (k >= 0) & (k < len(self.data))
        out = np.zeros(n, dtype=np.int16)
        out[ok] = self.data[k[ok]]
        return out


class ReplayMic:

    def __init__(self, mic_id, sample_rate, buffer_seconds):
        self.mic_id = mic_id
        self.serial = 'replay'
        self.sample_rate = sample_rate
        self.buffer = AudioBuffer(int(buffer_seconds * sample_rate), sample_rate)


class ReplayRecorder(Node):

    def __init__(self):
        super().__init__('replay_recorder')
        self.declare_parameter('mic_ids', ['mic0'])
        self.declare_parameter('wav_files', ['recordings/quiet_1s.wav'])
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('block_size', 4096)
        self.declare_parameter('buffer_seconds', 5.0)
        self.declare_parameter('max_samples', 38400)
        self.declare_parameter('start_on_first_request', True)
        self.declare_parameter('loop', False)
        self.declare_parameter('rate', 1.0)
        self.declare_parameter('delays_ms', [0.0])
        self.declare_parameter('stamp_jitter_ms', 0.0)

        p = {name: self.get_parameter(name).value for name in (
            'mic_ids', 'wav_files', 'sample_rate', 'block_size', 'buffer_seconds',
            'max_samples', 'start_on_first_request', 'loop', 'rate', 'delays_ms',
            'stamp_jitter_ms')}
        mic_ids = list(p['mic_ids'])
        wavs = list(p['wav_files'])
        if len(wavs) == 1:
            wavs = wavs * len(mic_ids)
        if len(wavs) != len(mic_ids):
            raise ValueError(f'{len(mic_ids)} mic_ids but {len(wavs)} wav_files')
        delays = [float(d) for d in p['delays_ms']]
        if delays == [0.0] or not delays:
            delays = [0.0] * len(mic_ids)
        if len(delays) != len(mic_ids):
            raise ValueError(f'{len(mic_ids)} mic_ids but {len(delays)} delays_ms')

        self.fs = int(p['sample_rate'])
        self.block = int(p['block_size'])
        self.max_samples = int(p['max_samples'])
        self.loop = bool(p['loop'])
        self.rate = float(p['rate'])
        self.jitter_ns = float(p['stamp_jitter_ms']) * 1e6
        self.mics = [ReplayMic(m, self.fs, float(p['buffer_seconds'])) for m in mic_ids]
        self.sources = [WavSource(w, round(d * 1e-3 * self.fs), self.fs)
                        for w, d in zip(wavs, delays)]
        self.length = max(s.length for s in self.sources)
        for mic, wav, d in zip(mic_ids, wavs, delays):
            self.get_logger().info(f'{mic}: {wav}' + (f' (+{d:g} ms)' if d else ''))

        self.started = threading.Event()
        self.stopping = threading.Event()
        self.srv = self.create_service(GetAudio, 'get_audio', self.get_audio_callback)
        self.thread = threading.Thread(target=self._produce, daemon=True)
        self.thread.start()
        if not p['start_on_first_request']:
            self.started.set()
            self.get_logger().info('Replay started')
        else:
            self.get_logger().info('Replay waits for the first get_audio request')

    def get_audio_callback(self, request, response):
        if not self.started.is_set():
            self.started.set()
            self.get_logger().info('First request: replay started')
        return handle_get_audio(request, response, self.mics, self.max_samples)

    def _produce(self):
        """Feed one block per mic at the replay rate, like the audio driver."""
        self.started.wait()
        rng = np.random.default_rng()
        t0 = time.monotonic()
        t0_ns = time.time_ns()
        index = 0
        while not self.stopping.is_set():
            if not self.loop and index >= self.length:
                self.get_logger().info(f'Replay finished after {index / self.fs:.1f} s of audio')
                return
            # a block becomes available once it has been "recorded"
            due = t0 + (index + self.block) / self.fs / self.rate
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            stamp = t0_ns + int(round(index * 1e9 / self.fs / self.rate))
            for mic, src in zip(self.mics, self.sources):
                jitter = int(rng.uniform(-1, 1) * self.jitter_ns) if self.jitter_ns else 0
                mic.buffer.write(src.read(index, self.block, self.loop), stamp + jitter)
            index += self.block

    def destroy_node(self):
        self.stopping.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ReplayRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
