"""
Find the chirp in one recording (no ROS in this file).

Steps:
1. Bandpass + notch filter (the same filter the template was made with).
2. Matched filter: slide the template over the recording. The magnitude of
   the result (the "envelope") peaks where the recording looks most like
   the template.
3. Noise floor = a low percentile of the envelope. Not the median: in a
   short recording the echoes can fill more than half of it.
4. The chirp is the first place where the envelope rises threshold_db above
   the noise floor. Its highest point within search_ms is the peak.

The recording from get_recording starts at the trigger, so the returned
onset is the time from the trigger until the chirp reached the mic.
"""

import json

import numpy as np
from scipy import signal


class Template:
    """One clean, filtered chirp made by the old p7_ping_detector tool."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.samples = d['samples'].astype(np.float64)
            self.sample_rate = int(d['sample_rate'])
            # Sample in the template where the chirp starts
            self.onset_index = int(d['onset_index'])
            # How much the filter delays the chirp
            self.filter_delay = float(d['filter_delay_samples'])
            filt = json.loads(str(d['meta']))['filter']

        # Filter: bandpass followed by the notches
        sections = [signal.butter(filt['bandpass_order'], filt['bandpass_hz'],
                                  btype='bandpass', fs=self.sample_rate, output='sos')]
        for f0 in filt['notch_hz']:
            b, a = signal.iirnotch(f0, filt['notch_q'], fs=self.sample_rate)
            sections.append(signal.tf2sos(b, a))
        self.sos = np.vstack(sections)

        # Complex template: |recording * kernel| is the envelope directly
        self.kernel = np.conj(signal.hilbert(self.samples)[::-1])


def detect_chirp(data, template, threshold_db=20.0, search_ms=6.0, min_match=0.2):
    """
    Find the first chirp in one recording.

    data: int16 samples. Returns None if no chirp was found, otherwise a dict:
      onset       sample where the chirp starts (with fractions of a sample)
      snr_db      envelope peak above the noise floor
      match       how much the chirp looks like the template, 0..1
      envelope    the whole matched-filter envelope (for plotting)
    """
    x = np.asarray(data, dtype=np.float64) / 32768.0
    L = len(template.samples)
    if len(x) < L:
        return None

    # 1. Filter. Start the filter as if x[0] had always been there (no jump at the start)
    zi = signal.sosfilt_zi(template.sos) * x[0]
    y, _ = signal.sosfilt(template.sos, x, zi=zi)

    # The template starts onset_index samples before the chirp. Pad with that many
    # zeros, so a chirp at the very start of the recording can still be found
    pad = template.onset_index
    y = np.concatenate([np.zeros(pad), y])

    # 2. Matched filter. envelope[k] compares the template with y[k:k+L]
    envelope = np.abs(signal.fftconvolve(y, template.kernel, mode='valid'))
    # Energy of y under the template, to compute the match
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    energy = cs[L:] - cs[:-L]

    # 3. Noise floor
    floor = np.percentile(envelope, 20)
    threshold = floor * 10 ** (threshold_db / 20)

    # 4. First crossing, then the highest point after it.
    #    Loud sounds that don't look like the chirp (low match) are skipped.
    n_search = int(round(search_ms * 1e-3 * template.sample_rate))
    start = 0
    while True:
        above = np.flatnonzero(envelope[start:] > threshold)
        if len(above) == 0:
            return None
        c = start + above[0]
        p = c + np.argmax(envelope[c:c + n_search])
        match = envelope[p] / np.sqrt(max(energy[p], 1e-300))
        if match >= min_match:
            break
        start = p + 1

    # Fit a parabola through the peak and its neighbours: position between samples
    delta = 0.0
    if 0 < p < len(envelope) - 1:
        a, b, c = envelope[p - 1:p + 2]
        if a - 2 * b + c < 0:
            delta = np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)

    return {
        'onset': p + delta + template.onset_index - pad - template.filter_delay,
        'snr_db': 20 * np.log10(envelope[p] / max(floor, 1e-300)),
        'match': match,
        'envelope': envelope,
    }
