"""
Streaming ping detector: audio blocks in, detections out.

Processing chain, applied block by block:

1. Prefilter (bandpass + notches), causal, state carried between blocks.
2. Matched filter: correlate with the complex (analytic) template using the
   FFT. The magnitude of the result is the envelope: a smooth curve that
   peaks where the recording looks most like the template.
3. Noise floor: median of the envelope over fixed windows of
   ``noise_window_s``. A sample is judged against the floor of the
   *previous* window, so the decision does not depend on the block size.
4. Direct-path picking: first threshold crossing, then the highest point
   within ``search_ms``, refined to a fraction of a sample with a parabola.
   Afterwards everything is ignored for ``holdoff_s`` (echoes).
   A candidate is rejected if its *match* is too low: the match is the
   envelope divided by the signal energy under the template (1.0 = the
   signal looks exactly like the template, 0 = nothing like it). This keeps
   loud bursts that do not look like a ping from blocking the real ping.
5. Quality checks: SNR, match, peak-to-sidelobe ratio, clipping, interval.

Feeding a file in blocks of any size gives the same detections as feeding it
in one piece. The structure (filter state, overlap of one template length,
a small look-ahead) is meant to be ported to the C++ real-time node.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import signal

from .config import Config
from .preprocess import design_filter, Prefilter
from .template import Template


@dataclass
class Detection:
    ping_index: int
    sample_index: int        # ping onset in the raw file, rounded
    sample_pos: float        # ping onset in the raw file, sub-sample
    time_s: float
    snr_db: float            # envelope peak above the noise floor
    match: float             # similarity to the template at the peak, 0..1
    pslr_db: float           # envelope peak above the largest sidelobe
    clipped: bool
    clipped_samples: int
    interval_samples: Optional[float]  # from the previous detected ping
    missed_before: int = 0   # estimated pings missed before this one
    flags: List[str] = field(default_factory=list)
    # matched-filter output index of the envelope peak (for plots)
    peak_index: int = 0

    @property
    def quality(self) -> str:
        return ';'.join(self.flags) if self.flags else 'ok'


@dataclass
class Trace:
    """Full intermediate signals, kept only when asked for (plots)."""

    raw: List[np.ndarray] = field(default_factory=list)
    filtered: List[np.ndarray] = field(default_factory=list)
    mf: List[np.ndarray] = field(default_factory=list)
    floors: Dict[int, float] = field(default_factory=dict)

    rejected: List[dict] = field(default_factory=list)

    def arrays(self):
        cat = (lambda parts, dt: np.concatenate(parts) if parts else np.zeros(0, dt))
        return (cat(self.raw, float), cat(self.filtered, float), cat(self.mf, complex))


def _ms(ms: float, fs: float) -> int:
    return int(round(ms * 1e-3 * fs))


class PingDetector:
    """Detect pings in a stream of audio blocks (full scale = 1.0)."""

    def __init__(self, config: Config, template: Template, trace: bool = False):
        fs = config.sample_rate
        if template.sample_rate != fs:
            raise ValueError(f'template is for {template.sample_rate} Hz, config says {fs} Hz')
        tf = template.meta.get('filter')
        if tf is not None and _filter_dict(config) != tf:
            raise ValueError('template was built with different filter settings '
                             f'({tf}); rebuild it or change the config')
        d = config.detection
        self.cfg = config
        self.fs = fs
        self.template = template
        self.prefilter = Prefilter(design_filter(config.filter, fs))
        self.kernel = np.conj(template.analytic()[::-1])
        self.L = len(template)
        self.n_search = max(1, _ms(d.search_ms, fs))
        self.n_side = (_ms(d.sidelobe_window_ms[0], fs), _ms(d.sidelobe_window_ms[1], fs))
        # a ping is decided once the whole search window AND the sidelobe
        # window after the latest possible peak are in, so the result never
        # depends on how the audio was split into blocks
        self.lookahead = self.n_search + self.n_side[1] + 2
        self.n_hold = int(round(d.holdoff_s * fs))
        self.n_win = max(1, int(round(d.noise_window_s * fs)))
        self.n_clip_pre = _ms(d.clip_pre_ms, fs)
        self.period = d.expected_period_s * fs
        self.tol = d.period_tolerance_ms * 1e-3 * fs
        self.ratio = 10 ** (d.threshold_db / 20)
        # onset = matched-filter index + this offset
        self.onset_offset = template.onset_index - template.filter_delay_samples

        self.n_in = 0                       # raw samples received
        self.y_tail = np.zeros(0)           # last L-1 filtered samples
        self.mf = np.zeros(0, complex)      # matched-filter output buffer
        self.en = np.zeros(0)               # filtered energy under the template
        self.mf0 = 0                        # index of mf[0] (and en[0])
        self.raw = np.zeros(0)              # raw sample buffer (clipping check)
        self.raw0 = 0
        self.floors: Dict[int, float] = {}  # noise-window id -> floor
        self.scan = 0                       # next matched-filter index to examine
        self.hold_until = 0
        self.last_pos: Optional[float] = None
        self.count = 0
        self.trace = Trace() if trace else None

    # ------------------------------------------------------------------ input

    def process(self, block: np.ndarray) -> List[Detection]:
        """Feed the next block; returns pings that could be decided so far."""
        x = np.asarray(block, dtype=np.float64)
        if len(x) == 0:
            return []
        y = self.prefilter.process(x)
        buf = np.concatenate([self.y_tail, y])
        start = self.n_in - len(self.y_tail)
        if len(buf) >= self.L:
            c = signal.fftconvolve(buf, self.kernel, mode='valid')
            # energy of the L filtered samples under the template, per position
            cs = np.concatenate([[0.0], np.cumsum(buf * buf)])
            e = cs[self.L:] - cs[:-self.L]
            if len(self.mf) == 0:
                self.mf0 = start
            self.mf = np.concatenate([self.mf, c])
            self.en = np.concatenate([self.en, e])
            if self.trace is not None:
                self.trace.mf.append(c)
        self.y_tail = buf[-(self.L - 1):] if self.L > 1 else np.zeros(0)
        self.raw = np.concatenate([self.raw, x])
        self.n_in += len(x)
        if self.trace is not None:
            self.trace.raw.append(x)
            self.trace.filtered.append(y)
        self._update_floors(final=False)
        found = self._scan(final=False)
        self._trim()
        return found

    def flush(self) -> List[Detection]:
        """End of stream: decide the remaining pings (flagged near_edge)."""
        self._update_floors(final=True)
        return self._scan(final=True)

    # -------------------------------------------------------------- internals

    def _mf_end(self) -> int:
        return self.mf0 + len(self.mf)

    def _update_floors(self, final: bool):
        end = self._mf_end()
        w = (max(self.floors) + 1) if self.floors else 0
        while (w + 1) * self.n_win <= end or (final and w * self.n_win < end):
            a = max(w * self.n_win, self.mf0) - self.mf0
            b = min((w + 1) * self.n_win, end) - self.mf0
            if b > a:
                self.floors[w] = float(np.median(np.abs(self.mf[a:b])))
                if self.trace is not None:
                    self.trace.floors[w] = self.floors[w]
            w += 1

    def floor_at(self, k: int) -> Optional[float]:
        """Noise floor used for matched-filter index k (None = not known yet)."""
        w = k // self.n_win
        if w - 1 in self.floors:
            return self.floors[w - 1]
        return self.floors.get(w)

    def _known_until(self) -> int:
        """First matched-filter index whose noise floor is not known yet."""
        if not self.floors:
            return 0
        return (max(self.floors) + 2) * self.n_win

    def _scan(self, final: bool) -> List[Detection]:
        found = []
        end = self._mf_end()
        while True:
            k0 = max(self.scan, self.hold_until, self.mf0)
            limit = min(end, self._known_until())
            if k0 >= limit:
                self.scan = max(self.scan, min(k0, limit))
                break
            env = np.abs(self.mf[k0 - self.mf0:limit - self.mf0])
            win = np.arange(k0, limit) // self.n_win
            floors = np.array([self.floor_at(w * self.n_win) for w in range(win[0], win[-1] + 1)])
            above = np.flatnonzero(env > self.ratio * floors[win - win[0]])
            if len(above) == 0:
                self.scan = limit
                break
            c = k0 + int(above[0])
            if not final and c + self.lookahead > end:
                self.scan = c          # wait for more data
                break
            det = self._make_detection(c, final)
            if det is not None:
                found.append(det)
        return found

    def _make_detection(self, c: int, final: bool) -> Optional[Detection]:
        d = self.cfg.detection
        end = self._mf_end()
        stop = min(c + self.n_search, end)
        env = np.abs(self.mf[c - self.mf0:stop - self.mf0])
        p = c + int(np.argmax(env))
        peak = env[p - c]
        floor = self.floor_at(p) or self.floor_at(c)
        snr_db = 20 * np.log10(peak / max(floor, 1e-300))
        match = float(peak / np.sqrt(max(self.en[p - self.mf0], 1e-300)))
        if match < d.min_match:
            # loud, but does not look like the ping: skip it, keep looking
            if self.trace is not None:
                self.trace.rejected.append({'peak_index': p, 'snr_db': float(snr_db),
                                            'match': match})
            self.scan = stop
            return None

        # sub-sample refinement: fit a parabola through the peak and its
        # two neighbours and take the top of the parabola
        delta = 0.0
        if self.mf0 < p < end - 1:
            a, b, cc = np.abs(self.mf[p - 1 - self.mf0:p + 2 - self.mf0])
            denom = a - 2 * b + cc
            if denom < 0:
                delta = float(np.clip(0.5 * (a - cc) / denom, -0.5, 0.5))
        pos = p + delta + self.onset_offset

        s0, s1 = p + self.n_side[0], min(p + self.n_side[1], end)
        side = np.abs(self.mf[s0 - self.mf0:s1 - self.mf0]) if s1 > s0 else np.zeros(0)
        pslr_db = 20 * np.log10(peak / side.max()) if len(side) else float('nan')

        onset = int(round(pos))
        r0 = max(onset - self.n_clip_pre, self.raw0)
        r1 = min(onset + self.L, self.raw0 + len(self.raw))
        seg = self.raw[r0 - self.raw0:r1 - self.raw0] if r1 > r0 else np.zeros(0)
        n_clip = int(np.sum(np.abs(seg) >= d.clip_level))
        clipped = n_clip >= d.clip_min_samples

        flags = []
        if snr_db < d.min_snr_db:
            flags.append('low_snr')
        if match < d.good_match:
            flags.append('low_match')
        if clipped:
            flags.append('clipped')
        if pslr_db < d.min_pslr_db:
            flags.append('low_pslr')
        near_start = c == 0 or onset - self.n_clip_pre < 0
        near_end = final and (p + self.n_side[1] > end or onset + self.L > self.n_in)
        if near_start or near_end:
            flags.append('near_edge')
        interval, missed = None, 0
        if self.last_pos is not None:
            interval = pos - self.last_pos
            n = int(round(interval / self.period))
            if n >= 2 and abs(interval - n * self.period) <= n * self.tol:
                missed = n - 1
                flags.append('missed_before')
            elif interval < self.period - self.tol:
                flags.append('interval_short')
            elif interval > self.period + self.tol:
                flags.append('interval_long')

        det = Detection(ping_index=self.count, sample_index=onset, sample_pos=pos,
                        time_s=pos / self.fs, snr_db=float(snr_db), match=match,
                        pslr_db=float(pslr_db),
                        clipped=clipped, clipped_samples=n_clip, interval_samples=interval,
                        missed_before=missed, flags=flags, peak_index=p)
        self.count += 1
        self.last_pos = pos
        self.hold_until = p + self.n_hold
        self.scan = self.hold_until
        return det

    def _trim(self):
        """Drop buffered data that can no longer be needed."""
        first_open_window = ((max(self.floors) + 1) * self.n_win) if self.floors else 0
        keep_mf = min(self.scan - 2, first_open_window)
        cut = keep_mf - self.mf0
        if cut > 0:
            self.mf = self.mf[cut:]
            self.en = self.en[cut:]
            self.mf0 += cut
        keep_raw = self.scan + int(np.floor(self.onset_offset)) - self.n_clip_pre - 2
        # never move raw0 past the samples we actually have: after a ping the
        # scan position jumps ahead by the hold-off, and the next block must
        # still line up with its true stream index
        keep_raw = min(keep_raw, self.raw0 + len(self.raw))
        cut = keep_raw - self.raw0
        if cut > 0:
            self.raw = self.raw[cut:]
            self.raw0 += cut


def _filter_dict(config: Config) -> dict:
    f = config.filter
    return {'bandpass_hz': [float(v) for v in f.bandpass_hz],
            'bandpass_order': int(f.bandpass_order),
            'notch_hz': [float(v) for v in f.notch_hz],
            'notch_q': float(f.notch_q)}


def detect_array(x: np.ndarray, config: Config, template: Template,
                 block_samples: Optional[int] = None, trace: bool = False):
    """Run the detector over an array; returns (detections, detector)."""
    det = PingDetector(config, template, trace=trace)
    n = block_samples or max(1, int(config.detection.block_s * config.sample_rate))
    found = []
    for i in range(0, len(x), n):
        found += det.process(x[i:i + n])
    found += det.flush()
    return found, det
