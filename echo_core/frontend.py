#One ping (7 mic recordings) -> echo image of 64 directions x 512 range bins. Plain numpy, no learning.
#Used by machine_learning (training) and the ROS node (robot). Steps in ping_to_image:
#1. Matched filter: each 5 ms chirp echo becomes a sharp 0.07 ms peak
#2. Sync: the direct chirp from the ring centre marks emission time per mic, no shared clock needed
#3. Subtract the direct chirp, so it does not hide echoes closer than about 0.85 m
#4. Delay-and-sum beamforming: per pixel, add each mic's signal at that pixel's echo time
#5. Envelope, x range^2 (spreading compensation), log
import functools
import os

import numpy as np

from echo_core import config

TEMPLATE = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), config.CHIRP_TEMPLATE_FILE))
RANGES_M = config.RANGE_MIN_M + (config.RANGE_MAX_M - config.RANGE_MIN_M) / config.N_RANGE_BINS * (
    np.arange(config.N_RANGE_BINS) + 0.5)  #(512,) bin centres, m


def speed_of_sound(temperature_c):
    return 331.3 + 0.606 * temperature_c  #m/s, temperature in deg C


def matched_filter(audio):
    #audio [mics, n] -> complex [mics, n]: index k = match of a chirp starting at sample k.
    #abs = envelope (strength), complex keeps the phase so beamforming can add signals.
    n = audio.shape[1]
    n_fft = 2 ** int(np.ceil(np.log2(n + len(TEMPLATE))))  #long enough that the end does not wrap round
    spectrum = np.fft.fft(audio, n_fft) * np.conj(np.fft.fft(TEMPLATE, n_fft))
    spectrum[:, n_fft // 2 + 1:] = 0  #drop negative frequencies -> analytic signal
    spectrum[:, 1:n_fft // 2] *= 2
    return np.fft.ifft(spectrum)[:, :n]


@functools.lru_cache(maxsize=8)  #the same few temperatures repeat, compute each once
def echo_delays(temperature_c):
    #-> int [7, 64, 512]: samples from the direct chirp to the echo of each pixel, per mic. Cached: do not modify.
    angles = np.radians(config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS))
    points = RANGES_M[None, :, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :]  #(64, 512, 2)
    mics = config.MIC_POSITIONS_M[:, None, None, :]  #(7, 1, 1, 2)
    #transducer -> point -> mic, minus transducer -> mic, because time counts from the direct chirp
    extra_path = RANGES_M + np.linalg.norm(points - mics, axis=-1) - np.linalg.norm(mics, axis=-1)  #(7, 64, 512)
    delay_s = extra_path / speed_of_sound(temperature_c) + config.MIC_DELAY_CORRECTION_S[:, None, None]
    return np.round(delay_s * config.SAMPLE_RATE_HZ).astype(int)


def ping_to_image(audio, temperature_c):
    #audio int16 [7, n], each starting less than DIRECT_SEARCH_S before the direct chirp.
    #-> float32 [64, 512], log echo strength, 0 = image median (about the noise), so gain only shifts values.
    signal, sample = _aligned_signals(audio, temperature_c)
    beam = signal[np.arange(config.N_MICS)[:, None, None], sample].sum(axis=0)  #(64, 512), complex

    strength = np.abs(beam) * RANGES_M**2  #undo spreading out and back
    return np.log(strength / (np.median(strength) + 1e-12) + 1e-12).astype(np.float32)  #1e-12 avoids log(0)


def ping_to_mic_channels(audio, temperature_c):
    #Like ping_to_image, but the 7 mics are not summed: each channel is one mic's echo strength (envelope)
    #at the delay of each pixel. A network can then learn per-mic trust and timing corrections itself.
    #-> float32 [7, 64, 512], log, 0 = that mic's median, so per-mic gain only shifts values.
    signal, sample = _aligned_signals(audio, temperature_c)
    strength = np.abs(signal)[np.arange(config.N_MICS)[:, None, None], sample] * RANGES_M**2  #(7, 64, 512)
    median = np.median(strength, axis=(1, 2), keepdims=True)
    return np.log(strength / (median + 1e-12) + 1e-12).astype(np.float32)


def _aligned_signals(audio, temperature_c):
    #Steps 1-3 and the pixel delays of step 4. -> matched-filter output complex [7, n], sample index int [7, 64, 512]
    x = audio.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)  #remove DC offset
    search = round(config.DIRECT_SEARCH_S * config.SAMPLE_RATE_HZ)
    direct = np.abs(matched_filter(x)[:, :search]).argmax(axis=1)  #(7,) sample where the direct chirp starts

    for mic, start in enumerate(direct):  #subtract the best-fitting template copy at the direct chirp
        t = TEMPLATE[:x.shape[1] - start]  #shorter if the window ends first
        segment = x[mic, start:start + len(t)]
        segment -= (segment @ t) / (t @ t) * t  #edits x in place
    #shortcut: one template for all mics removes only part of the direct chirp, per-mic templates remove more
    signal = matched_filter(x)  #(7, n)

    sample = direct[:, None, None] + echo_delays(round(temperature_c, 1))  #(7, 64, 512)
    sample = np.minimum(sample, x.shape[1] - 1)  #beyond the window: cannot happen with 50 ms and 5 m
    return signal, sample
