"""
Ring buffer for one microphone's audio stream.

The audio callback writes blocks at the end; service calls read from any
position that is still in the buffer. Positions are "stream indices": sample
0 is the first sample since the recorder started, and they only grow.

Every block remembers
* when its first sample was captured (to convert sample positions to time),
* whether samples were lost just before it (a driver overflow).

Thread-safe: the audio thread writes while ROS callbacks read. No ROS code
in here, so it can be tested and reused by the replay node.
"""

from collections import deque
from dataclasses import dataclass
import threading

import numpy as np


@dataclass
class Chunk:
    first_sample_index: int     # stream index of data[0]
    data: np.ndarray            # int16, a copy
    stamp_ns: int               # estimated capture time of data[0], ns since the epoch
    gap: bool                   # samples are missing just before data[0]
    newest_sample_index: int    # samples written so far


class AudioBuffer:

    def __init__(self, capacity: int, sample_rate: int):
        if capacity <= 0:
            raise ValueError('capacity must be positive')
        self.capacity = int(capacity)
        self.sample_rate = int(sample_rate)
        self._buf = np.zeros(self.capacity, dtype=np.int16)
        self._newest = 0
        self._blocks = deque()      # (first_index, stamp_ns, discontinuity)
        self._lock = threading.Lock()

    @property
    def newest_sample_index(self) -> int:
        return self._newest

    @property
    def oldest_sample_index(self) -> int:
        return max(0, self._newest - self.capacity)

    def write(self, samples, stamp_ns: int, discontinuity: bool = False):
        """
        Append one block (called from the audio thread: copy only).

        stamp_ns: capture time of the block's first sample.
        discontinuity: samples were lost just before this block.
        """
        x = np.asarray(samples, dtype=np.int16).reshape(-1)
        n = len(x)
        if n == 0:
            return
        cap = self.capacity
        with self._lock:
            first = self._newest
            if n >= cap:                         # only the last `cap` samples fit
                x = x[n - cap:]
                pos = (first + n - cap) % cap
                self._buf[pos:] = x[:cap - pos]
                self._buf[:pos] = x[cap - pos:]
            else:
                pos = first % cap
                k = min(n, cap - pos)
                self._buf[pos:pos + k] = x[:k]
                self._buf[:n - k] = x[k:]
            self._blocks.append((first, int(stamp_ns), bool(discontinuity)))
            self._newest = first + n
            oldest = max(0, self._newest - cap)
            while len(self._blocks) > 1 and self._blocks[1][0] <= oldest:
                self._blocks.popleft()

    def read(self, from_index: int, max_samples: int) -> Chunk:
        """
        Return up to max_samples starting at from_index.

        from_index 0 means "no cursor yet": return the newest max_samples
        (for a recorder that just started, that is everything from 0).
        If from_index is no longer in the buffer (overwritten) or lies in the
        future (the recorder was restarted), gap is set and the newest data
        is returned instead. A chunk never spans a driver overflow: it stops
        just before it, and the next read starts there with gap set.
        """
        max_samples = max(0, int(max_samples))
        with self._lock:
            newest = self._newest
            oldest = max(0, newest - self.capacity)
            gap = False
            if from_index <= 0:
                start = max(oldest, newest - max_samples)
            elif from_index > newest or from_index < oldest:
                gap = True
                start = max(oldest, newest - max_samples)
            else:
                start = from_index
            end = min(newest, start + max_samples)
            for first, _, lost in self._blocks:
                if first >= end:
                    break
                if not lost:
                    continue
                if first == start and from_index > 0:
                    gap = True
                elif first > start:
                    end = first
                    break
            data = self._copy(start, end)
            stamp = self._stamp_of(start)
        return Chunk(start, data, stamp, gap, newest)

    def window(self, start: int, end: int) -> Chunk:
        """Return the samples [start, end), clipped to what is in the buffer."""
        with self._lock:
            newest = self._newest
            oldest = max(0, newest - self.capacity)
            start = min(max(start, oldest), newest)
            end = min(max(end, start), newest)
            return Chunk(start, self._copy(start, end), self._stamp_of(start), False, newest)

    def _copy(self, start: int, end: int) -> np.ndarray:
        n = end - start
        if n <= 0:
            return np.zeros(0, dtype=np.int16)
        pos = start % self.capacity
        if pos + n <= self.capacity:
            return self._buf[pos:pos + n].copy()
        return np.concatenate([self._buf[pos:], self._buf[:n - (self.capacity - pos)]])

    def _stamp_of(self, index: int) -> int:
        """Capture time of a stream index, from the block that contains it."""
        if not self._blocks:
            return 0
        ref = self._blocks[0]
        for block in reversed(self._blocks):
            if block[0] <= index:
                ref = block
                break
        first, stamp, _ = ref
        return stamp + int(round((index - first) * 1e9 / self.sample_rate))
