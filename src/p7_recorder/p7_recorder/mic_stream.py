import glob
import os
import re
import time

from p7_recorder.audio_buffer import AudioBuffer
import sounddevice as sd


AUDIOMOTH_VENDOR_ID = '16d0'
AUDIOMOTH_PRODUCT_ID = '06f3'


def _read_sysfs(path):
    """Read a single-line sysfs file, or return None if it doesn't exist."""
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def find_audiomoth_cards():
    """
    Return {usb_serial: alsa_card_number} for every connected AudioMoth.

    Each ALSA sound card appears as /sys/class/sound/cardN. Its 'device'
    link points to the USB interface (e.g. .../1-2.3/1-2.3:1.0), and the
    parent of that interface is the USB device itself, which has the
    idVendor, idProduct and serial files.
    """
    cards = {}
    for card_path in glob.glob('/sys/class/sound/card[0-9]*'):
        card_number = int(os.path.basename(card_path)[len('card'):])

        interface_path = os.path.realpath(os.path.join(card_path, 'device'))
        usb_device_path = os.path.dirname(interface_path)

        vendor = _read_sysfs(os.path.join(usb_device_path, 'idVendor'))
        product = _read_sysfs(os.path.join(usb_device_path, 'idProduct'))
        if vendor != AUDIOMOTH_VENDOR_ID or product != AUDIOMOTH_PRODUCT_ID:
            continue

        serial = _read_sysfs(os.path.join(usb_device_path, 'serial'))
        if serial:
            cards[serial] = card_number

    return cards


class MicStream:
    # Class to define audiomoths with its own stream and ring buffer

    def __init__(self, mic_id, serial, sample_rate, block_size, buffer_seconds, logger):
        self.mic_id = mic_id
        self.serial = serial
        self.sample_rate = int(sample_rate)
        self.logger = logger.get_child(mic_id)

        self.device_index = self.serial_lookup(serial)
        self.logger.info(f'Serial {serial} -> device {self.device_index}')

        # Last buffer_seconds of audio + capture time of every block
        self.buffer = AudioBuffer(int(buffer_seconds * self.sample_rate), self.sample_rate)
        # Counted in the audio callback, logged elsewhere (no logging in the callback)
        self.overflows = 0
        self.status_count = 0

        self.stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype='int16',
            blocksize=block_size,
            device=self.device_index,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status):
        # Runs on PortAudio's audio thread, every block_size samples. Only copy
        # the data and note the time here: logging or ROS calls can block and
        # make the driver drop samples.
        now_ns = time.time_ns()
        # PortAudio's estimate of how long ago the first sample of this block
        # was captured (ADC time). Fall back to one block length if unknown.
        latency = time_info.currentTime - time_info.inputBufferAdcTime
        if not 0.0 <= latency < 1.0:
            latency = frames / self.sample_rate
        lost = bool(status.input_overflow)
        if status:
            self.status_count += 1
        if lost:
            self.overflows += 1
        self.buffer.write(indata[:, 0], now_ns - int(latency * 1e9),
                          discontinuity=lost and self.buffer.newest_sample_index > 0)

    @property
    def sample_counter(self):
        # Samples recorded so far (= stream index of the next sample)
        return self.buffer.newest_sample_index

    def get_window(self, trigger_sample, pre_samples, post_samples):
        """
        Return the samples from (trigger - pre) to (trigger + post).

        If the buffer doesn't cover the whole range, an error is logged and
        the part that exists is returned, so the result can be shorter.
        """
        return self.get_window_chunk(trigger_sample, pre_samples, post_samples).data

    def get_window_chunk(self, trigger_sample, pre_samples, post_samples):
        """Like get_window, but returns an audio_buffer.Chunk (with index and time)."""
        start = trigger_sample - pre_samples
        end = trigger_sample + post_samples
        chunk = self.buffer.window(start, end)
        if chunk.first_sample_index > start:
            self.logger.error(
                f'Not enough pre-trigger data (missing {chunk.first_sample_index - start} '
                'samples). Increase buffer_seconds?'
            )
        if chunk.first_sample_index + len(chunk.data) < end:
            self.logger.error(
                f'Not enough post-trigger data: requested end={end}, '
                f'available={chunk.newest_sample_index}'
            )
        return chunk

    def start(self):
        self.stream.start()

    def close(self):
        self.stream.stop()
        self.stream.close()

    def serial_lookup(self, serial):
        """
        Find the sounddevice input device belonging to the AudioMoth
        with the given USB serial number.

        serial -> ALSA card number (via sysfs) -> sounddevice index
        (via the '(hw:N,M)' part of PortAudio's device name).
        """
        self.logger.info(f'Searching for AudioMoth with serial: {serial}')

        cards = find_audiomoth_cards()
        if serial not in cards:
            connected = ', '.join(sorted(cards)) or 'none'
            raise RuntimeError(
                f'AudioMoth with serial {serial} was not found. '
                f'Connected AudioMoths: {connected}'
            )

        card = cards[serial]
        self.logger.info(f'Serial {serial} is ALSA card {card}')

        hw_pattern = re.compile(rf'\(hw:{card},\d+\)')
        for index, device in enumerate(sd.query_devices()):
            if device['max_input_channels'] > 0 and hw_pattern.search(device['name']):
                self.logger.info(f"Using device {index}: {device['name']}")
                return index

        raise RuntimeError(
            f'AudioMoth {serial} is ALSA card {card}, but sounddevice has no '
            f'input device for hw:{card}. Was it plugged in after the node started?'
        )
