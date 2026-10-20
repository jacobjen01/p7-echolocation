import glob
import os
import re
from collections import deque

import numpy as np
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
    # Class to define audiomoths with its own stream, buffer and sample deque

    def __init__(self, mic_id, serial, sample_rate, block_size, deque_size, logger):
        self.mic_id = mic_id
        self.serial = serial
        self.logger = logger.get_child(mic_id)

        self.device_index = self.serial_lookup(serial)
        self.logger.info(f'Serial {serial} -> device {self.device_index}')

        self.sample_counter = 0
        self.latest = deque(maxlen=deque_size)

        self.stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype='int16',
            blocksize=block_size,
            device=self.device_index,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.logger.warn(f'{self.serial}: {status}')

        samples = indata[:, 0].copy()
        self.latest.append((self.sample_counter, samples))
        self.sample_counter += len(samples)

    def get_window(self, trigger_sample, pre_samples, post_samples):
        """
        Return the samples from (trigger - pre) to (trigger + post).

        If the buffer doesn't cover the whole range, an error is logged and
        the part that exists is returned, so the result can be shorter.
        """
        # Copy the deque first: the audio callback keeps appending to it
        # from another thread while we work.
        blocks = list(self.latest)
        if not blocks:
            self.logger.error('No audio in buffer')
            return np.zeros(0, dtype=np.int16)

        audio = np.concatenate([block for _, block in blocks])
        first_sample = blocks[0][0]

        start = trigger_sample - pre_samples - first_sample
        end = trigger_sample + post_samples - first_sample

        if start < 0:
            self.logger.error(
                f'Not enough pre-trigger data (missing {-start} samples). '
                'Increase deque_size?'
            )
            start = 0

        if end > len(audio):
            self.logger.error(
                f'Not enough post-trigger data: requested end={end}, '
                f'available={len(audio)}'
            )
            end = len(audio)

        return audio[start:end]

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