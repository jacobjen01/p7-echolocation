"""
The ping template: one clean, filtered example of the direct-path ping.

The matched filter slides this template along the recording. The template is
stored together with the facts needed to interpret detections:

* ``onset_index``: the sample inside the template where the ping starts. A
  detection reports where this sample lands in the recording, so "sample
  index" always means "ping onset", not "correlation peak".
* ``filter_delay_samples``: how much the (causal) prefilter delays the ping;
  subtracted so positions refer to the raw file.
* ``filter`` settings it was made with: detection must use the same ones,
  otherwise the template no longer matches the filtered recording.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from scipy import signal


@dataclass
class Template:
    samples: np.ndarray
    sample_rate: int
    onset_index: int
    filter_delay_samples: float = 0.0
    center_hz: float = 0.0
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.samples)

    def analytic(self) -> np.ndarray:
        """
        Complex version of the template (real part = template).

        Correlating the recording with this complex template gives the
        matched-filter output *and* its envelope in one step: the magnitude
        of the complex result is the envelope.
        """
        return signal.hilbert(self.samples)

    def autocorrelation(self, frac_shift: float = 0.0) -> np.ndarray:
        """
        Complex matched-filter response to the template itself.

        Index ``len - 1`` is lag 0. This is what the detector output looks
        like around a perfect, echo-free ping: its side peaks are the
        "ghost peaks" that are not obstacles. ``frac_shift`` delays the
        template copy by a fraction of a sample first, to match a detection
        whose peak lies between samples.
        """
        t = self.samples if frac_shift == 0 else fractional_shift(self.samples, frac_shift)
        kernel = np.conj(self.analytic()[::-1])
        return signal.fftconvolve(t, kernel, mode='full')

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, samples=self.samples, sample_rate=self.sample_rate,
                 onset_index=self.onset_index,
                 filter_delay_samples=self.filter_delay_samples,
                 center_hz=self.center_hz, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path) -> 'Template':
        with np.load(path, allow_pickle=False) as d:
            return cls(samples=d['samples'].astype(np.float64),
                       sample_rate=int(d['sample_rate']),
                       onset_index=int(d['onset_index']),
                       filter_delay_samples=float(d['filter_delay_samples']),
                       center_hz=float(d['center_hz']),
                       meta=json.loads(str(d['meta'])))


def fractional_shift(x: np.ndarray, delay: float) -> np.ndarray:
    """
    Delay a signal by a (possibly fractional) number of samples.

    Done in the frequency domain: a delay is a phase that grows linearly
    with frequency. The signal is zero-padded so nothing wraps around as
    long as ``|delay|`` is small compared with the padding.
    """
    n = len(x)
    pad = int(np.ceil(abs(delay))) + 16
    nfft = 1 << int(np.ceil(np.log2(n + 2 * pad)))
    spec = np.fft.rfft(np.concatenate([np.zeros(pad), x]), nfft)
    freqs = np.fft.rfftfreq(nfft)
    shifted = np.fft.irfft(spec * np.exp(-2j * np.pi * freqs * delay), nfft)
    return shifted[pad:pad + n]


def spectral_centroid(x: np.ndarray, fs: float) -> float:
    """Energy-weighted mean frequency (Hz)."""
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    return float(np.sum(freqs * power) / np.sum(power))
