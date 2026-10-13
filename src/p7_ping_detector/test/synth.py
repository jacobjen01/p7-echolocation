"""Synthetic test signals: pings at exactly known (fractional) positions."""

import numpy as np

FS = 384000


def ping(t: np.ndarray) -> np.ndarray:
    """
    Return a ping like the real one: a short burst, then a slower down-sweep.

    ``t`` is time in seconds since the ping onset; the function can be
    evaluated at any time, so a ping can be placed at a fractional sample
    position without interpolation.
    """
    out = np.zeros_like(t)
    a = (t >= 0) & (t < 1e-3)                    # 0-1 ms burst, 90 -> 45 kHz
    ta = t[a]
    out[a] = np.sin(np.pi * ta / 1e-3) ** 2 * np.sin(
        2 * np.pi * (90e3 * ta - 0.5 * 45e3 / 1e-3 * ta ** 2))
    b = (t >= 1.5e-3) & (t < 5e-3)               # 1.5-5 ms sweep, 60 -> 40 kHz
    tb = t[b] - 1.5e-3
    out[b] = 0.5 * np.sin(np.pi * tb / 3.5e-3) ** 2 * np.sin(
        2 * np.pi * (60e3 * tb - 0.5 * 20e3 / 3.5e-3 * tb ** 2))
    return out


def recording(positions, seconds: float, amplitude=0.05, noise=1e-4, tone=None,
              seed=0) -> np.ndarray:
    """
    Noise plus pings whose onsets are at the given (fractional) samples.

    ``amplitude`` may be a list (one value per ping). ``tone`` = (Hz, amplitude).
    """
    n = int(seconds * FS)
    rng = np.random.default_rng(seed)
    x = noise * rng.standard_normal(n)
    amps = np.broadcast_to(np.asarray(amplitude, float), (len(positions),))
    t = np.arange(n) / FS
    for p, a in zip(positions, amps):
        lo, hi = max(0, int(p) - 10), min(n, int(p) + int(6e-3 * FS))
        x[lo:hi] += a * ping(t[lo:hi] - p / FS)
    if tone is not None:
        x += tone[1] * np.sin(2 * np.pi * tone[0] * t)
    return x
