"""
Build a ping template by aligning and averaging many clean pings.

Why average? Every ping is (nearly) the same sound, but the noise in each
recording is different. Adding N aligned pings makes the ping N times
stronger and the noise only sqrt(N) times stronger, so averaging 60 pings
lowers the noise by about 18 dB.

Steps:

1. Provisional template: the strongest ping of the first file, cut out
   around its envelope peak.
2. Detect all pings with the normal detector and that provisional template.
3. Keep clean pings only: not clipped, not near the file edge.
4. Cut a window around each ping and align it to a fraction of a sample:
   cross-correlate with the current average, refine the peak with a
   parabola, shift with a frequency-domain delay. Repeat a few times,
   dropping pings that do not look like the average.
5. Find the onset on the average, crop, taper the ends, normalise.
"""

from datetime import date
from pathlib import Path
from typing import List, Sequence

import numpy as np
from scipy import signal

from .config import Config
from .detect import _filter_dict, detect_array
from .preprocess import design_filter, filter_signal, group_delay_samples
from .template import fractional_shift, spectral_centroid, Template
from .wavio import read_all


def _onset_of(x: np.ndarray, level_db: float) -> int:
    """First sample whose envelope reaches level_db relative to the peak."""
    env = np.abs(signal.hilbert(x))
    return int(np.flatnonzero(env >= env.max() * 10 ** (level_db / 20))[0])


def _provisional(y: np.ndarray, cfg: Config) -> Template:
    fs = cfg.sample_rate
    b = cfg.template_build
    n_len = int(round(b.length_ms * 1e-3 * fs))
    n_pre = int(round(b.pre_ms * 1e-3 * fs))
    env = np.abs(signal.hilbert(y))
    p = int(np.argmax(env))
    # walk back from the peak to where the ping starts
    level = env[p] * 10 ** (b.onset_db / 20)
    lo = max(0, p - n_len)
    below = np.flatnonzero(env[lo:p] < level)
    onset = lo + (int(below[-1]) + 1 if len(below) else 0)
    s = max(0, onset - n_pre)
    return Template(samples=y[s:s + n_len].copy(), sample_rate=fs, onset_index=onset - s)


def _align(windows: np.ndarray, n_len: int, margin: int, iterations: int, min_corr: float):
    """Align windows (each n_len + 2*margin long) on their average."""
    keep = np.ones(len(windows), bool)
    rows = windows
    for _ in range(iterations):
        avg = rows[keep].mean(axis=0)
        ref = avg[margin:margin + n_len]
        shifted, corr = [], []
        for w in windows:
            c = signal.correlate(w, ref, mode='valid')     # 2*margin + 1 lags
            k = int(np.argmax(c))
            d = 0.0
            if 0 < k < len(c) - 1:
                den = c[k - 1] - 2 * c[k] + c[k + 1]
                if den < 0:
                    d = 0.5 * (c[k - 1] - c[k + 1]) / den
            s = fractional_shift(w, margin - (k + d))
            shifted.append(s)
            core = s[margin:margin + n_len]
            corr.append(np.dot(core, ref) / (np.linalg.norm(core) * np.linalg.norm(ref) + 1e-300))
        rows = np.array(shifted)
        keep = np.array(corr) >= min_corr
        if not keep.any():
            raise RuntimeError('no ping correlates well with the average; '
                               'lower template_build.min_corr?')
    return rows[keep].mean(axis=0), keep, np.array(corr)


def build_template(paths: Sequence, cfg: Config, log=print) -> Template:
    fs = cfg.sample_rate
    b = cfg.template_build
    sos = design_filter(cfg.filter, fs)
    n_len = int(round(b.length_ms * 1e-3 * fs))
    n_pre = int(round(b.pre_ms * 1e-3 * fs))
    margin = int(round(b.max_shift_ms * 1e-3 * fs)) + n_pre + n_len // 2

    provisional = None
    windows: List[np.ndarray] = []
    used, skipped = [], {}
    for path in paths:
        sr, x = read_all(path, cfg.channel)
        if sr != fs:
            raise ValueError(f'{path}: sample rate {sr}, expected {fs}')
        y = filter_signal(sos, x)
        if provisional is None:
            provisional = _provisional(y, cfg)
        dets, _ = detect_array(x, cfg, provisional)
        n_used = 0
        for d in dets:
            if d.clipped or 'near_edge' in d.flags:
                skipped[d.quality] = skipped.get(d.quality, 0) + 1
                continue
            s = d.sample_index - n_pre - margin
            if s < 0 or s + n_len + 2 * margin > len(y):
                continue
            w = y[s:s + n_len + 2 * margin]
            # undo the fractional part of the detected position
            windows.append(fractional_shift(w, -(d.sample_pos - d.sample_index)))
            n_used += 1
        used.append({'file': Path(path).name, 'detected': len(dets), 'used': n_used})
        log(f'  {Path(path).name}: {len(dets)} pings detected, {n_used} used')
    if len(windows) < 2:
        raise RuntimeError('fewer than 2 clean pings found; nothing to average')

    avg, keep, corr = _align(np.array(windows), n_len, margin, b.iterations, b.min_corr)
    log(f'  aligned {keep.sum()} of {len(keep)} pings '
        f'(correlation with average: median {np.median(corr):.3f}, min {corr.min():.3f})')

    # final crop: onset at pre_ms, total length_ms, gently tapered ends
    onset = _onset_of(avg, b.onset_db)
    s = onset - n_pre
    if s < 0 or s + n_len > len(avg):
        raise RuntimeError('ping onset too close to the window edge; increase max_shift_ms')
    t = avg[s:s + n_len] * signal.windows.tukey(n_len, 0.1)
    t /= np.linalg.norm(t)
    center = spectral_centroid(t, fs)
    return Template(
        samples=t, sample_rate=fs, onset_index=n_pre,
        filter_delay_samples=group_delay_samples(sos, center, fs),
        center_hz=center,
        meta={'sources': used, 'n_pings': int(keep.sum()),
              'n_rejected_corr': int((~keep).sum()), 'skipped': skipped,
              'filter': _filter_dict(cfg), 'build': vars(b).copy(),
              'created': date.today().isoformat()})
