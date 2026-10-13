"""
Filtering before the matched filter: bandpass plus narrow notches.

All filters are causal IIR biquads ("second-order sections", SOS) run
forward only, with their state carried from block to block. That is exactly
what a C++ real-time node can do, so both implementations give the same
numbers. A separate DC-removal step is not needed: a bandpass has zero gain
at 0 Hz, and the filter state is started as if the first sample had always
been there, so a DC offset does not cause a start-up transient.
"""

import numpy as np
from scipy import signal

from .config import FilterConfig


def design_filter(cfg: FilterConfig, fs: float) -> np.ndarray:
    """Bandpass followed by all notches, stacked into one SOS array."""
    sections = [signal.butter(cfg.bandpass_order, cfg.bandpass_hz, btype='bandpass',
                              fs=fs, output='sos')]
    for f0 in cfg.notch_hz:
        b, a = signal.iirnotch(f0, cfg.notch_q, fs=fs)
        sections.append(signal.tf2sos(b, a))
    return np.vstack(sections)


class Prefilter:
    """Stateful filter: feed blocks in order, get filtered blocks back."""

    def __init__(self, sos: np.ndarray):
        self.sos = sos
        self.zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        if self.zi is None:
            # steady state for a constant input equal to the first sample
            self.zi = signal.sosfilt_zi(self.sos) * x[0]
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return y


def filter_signal(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Filter a whole array (same result as feeding it block by block)."""
    return Prefilter(sos).process(np.asarray(x, dtype=np.float64))


def group_delay_samples(sos: np.ndarray, f_hz: float, fs: float) -> float:
    """
    Delay (in samples) the filter adds to a narrow-band signal at f_hz.

    A causal filter delays the ping a little. The delay of the ping's
    envelope is the filter's group delay near the ping's centre frequency.
    The detector subtracts it, so reported positions refer to the raw file.
    """
    df = 50.0
    _, h = signal.sosfreqz(sos, worN=[f_hz - df, f_hz + df], fs=fs)
    dphi = np.angle(h[1] / h[0])
    domega = 2 * np.pi * (2 * df) / fs
    return float(-dphi / domega)


def response_db(sos: np.ndarray, f_hz, fs: float) -> np.ndarray:
    """Filter gain in dB at the given frequencies."""
    _, h = signal.sosfreqz(sos, worN=np.atleast_1d(np.asarray(f_hz, dtype=float)), fs=fs)
    return 20 * np.log10(np.abs(h) + 1e-300)
