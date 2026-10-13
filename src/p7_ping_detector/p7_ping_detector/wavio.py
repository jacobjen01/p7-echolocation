"""
WAV reading in blocks, so long recordings never sit in memory twice.

The file is memory-mapped: only the block being processed is converted to
float. Samples are scaled so that full scale is 1.0 for every format.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple
import warnings

import numpy as np
from scipy.io import wavfile


@dataclass
class WavInfo:
    path: Path
    sample_rate: int
    n_samples: int
    channels: int
    dtype: str

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate


def _open(path):
    with warnings.catch_warnings():
        # files written by soundfile carry extra chunks scipy does not know
        warnings.simplefilter('ignore', wavfile.WavFileWarning)
        return wavfile.read(str(path), mmap=True)


def _scale(dtype) -> float:
    dtype = np.dtype(dtype)
    if dtype.kind == 'f':
        return 1.0
    if dtype == np.uint8:
        raise ValueError('8-bit WAV files are not supported')
    return float(2 ** (8 * dtype.itemsize - 1))


def wav_info(path) -> WavInfo:
    fs, data = _open(path)
    channels = 1 if data.ndim == 1 else data.shape[1]
    return WavInfo(Path(path), int(fs), int(data.shape[0]), channels, str(data.dtype))


def read_blocks(path, block_samples: int, channel: int = 0,
                start: int = 0, stop=None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (first_sample_index, block) with samples as float64, full scale 1.0."""
    fs, data = _open(path)
    if data.ndim == 2:
        data = data[:, channel]
    elif channel != 0:
        raise ValueError(f'{path} is mono, channel {channel} does not exist')
    scale = _scale(data.dtype)
    stop = data.shape[0] if stop is None else min(stop, data.shape[0])
    for first in range(start, stop, block_samples):
        last = min(first + block_samples, stop)
        yield first, np.asarray(data[first:last], dtype=np.float64) / scale


def read_all(path, channel: int = 0, start: int = 0, stop=None) -> Tuple[int, np.ndarray]:
    """Read (a part of) a file at once: (sample_rate, samples)."""
    info = wav_info(path)
    n = (info.n_samples if stop is None else min(stop, info.n_samples)) - start
    blocks = [b for _, b in read_blocks(path, max(n, 1), channel, start, stop)]
    return info.sample_rate, (np.concatenate(blocks) if blocks else np.zeros(0))
