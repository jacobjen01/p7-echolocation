#One ping (7 mic recordings) -> echo image of 64 directions x 512 range bins. Plain numpy, no learning.
#Used by machine_learning (training) and the ROS node (robot). Steps in ping_to_image:
#1. Matched filter: each 5 ms chirp echo becomes a sharp 0.07 ms peak
#2. Sync: the direct chirp from the ring centre marks emission time per mic, no shared clock needed.
#   Found with each mic's own template (session_templates), the shared one often picks a side peak.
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


def matched_filter(audio, template=TEMPLATE):
    #audio [mics, n], template [L] or one per mic [mics, L] -> complex [mics, n]: index k = match of a chirp starting at sample k.
    #abs = envelope (strength), complex keeps the phase so beamforming can add signals.
    n = audio.shape[1]
    n_fft = 2 ** int(np.ceil(np.log2(n + template.shape[-1])))  #long enough that the end does not wrap round
    spectrum = np.fft.fft(audio, n_fft) * np.conj(np.fft.fft(template, n_fft))
    spectrum[:, n_fft // 2 + 1:] = 0  #drop negative frequencies -> analytic signal
    spectrum[:, 1:n_fft // 2] *= 2
    return np.fft.ifft(spectrum)[:, :n]


def beam_angles():
    #-> [64 * BEAMS_PER_ROW] rad, BEAMS_PER_ROW beams spread over each image row
    sub = config.DIRECTION_STEP_DEG * ((np.arange(config.BEAMS_PER_ROW) + 0.5) / config.BEAMS_PER_ROW - 0.5)
    return np.radians(config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS)[:, None] + sub).ravel()


@functools.lru_cache(maxsize=1)
def facing_beams():
    #-> per mic: indices of the beams within FACING_DEG of it. The cone housing hides the other mics (only bent sound reaches them).
    mic_angles = np.arctan2(config.MIC_POSITIONS_M[:, 1], config.MIC_POSITIONS_M[:, 0])
    facing = np.cos(beam_angles()[None, :] - mic_angles[:, None]) > np.cos(np.radians(config.FACING_DEG))
    return [np.flatnonzero(f) for f in facing]


@functools.lru_cache(maxsize=8)  #the same few temperatures repeat, compute each once
def echo_delays(temperature_c):
    #-> int [7, 64 * BEAMS_PER_ROW, 512]: samples from the direct chirp to the echo of each beam, per mic. Cached: do not modify.
    angles = beam_angles()
    points = RANGES_M[None, :, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :]  #(beams, 512, 2)
    mics = config.MIC_POSITIONS_M[:, None, None, :]  #(7, 1, 1, 2)
    #transducer -> point -> mic, minus transducer -> mic, because time counts from the direct chirp
    extra_path = RANGES_M + np.linalg.norm(points - mics, axis=-1) - np.linalg.norm(mics, axis=-1)  #(7, beams, 512)
    delay_s = extra_path / speed_of_sound(temperature_c) + config.MIC_DELAY_CORRECTION_S[:, None, None]
    return np.round(delay_s * config.SAMPLE_RATE_HZ).astype(int)


def find_direct(audio, templates=None):
    #audio [7, n] -> int [7]: sample where each mic's direct chirp starts (strongest match in the first DIRECT_SEARCH_S)
    template = TEMPLATE if templates is None else templates
    search = round(config.DIRECT_SEARCH_S * config.SAMPLE_RATE_HZ)
    return np.abs(matched_filter(audio[:, :search + template.shape[-1]], template)[:, :search]).argmax(axis=1)


def sync_session(direct):
    #direct [N, 7] per-ping direct-chirp samples of one session -> [N, 7] cleaned.
    #Each mic = fixed offset + slow clock drift (straight line) + lost USB packets (whole jumps, they last).
    #A mic off its line on a ping (side peak picked) keeps its line and its last jump count.
    jump = config.USB_PACKET_SAMPLES
    wrap = lambda d: (d + jump // 2) % jump - jump // 2  #distance to the nearest whole number of jumps
    n = np.arange(len(direct))
    line = np.zeros(direct.shape)
    for m in range(1, config.N_MICS):
        r = (direct[:, m] - direct[:, 0]).astype(np.float64)  #vs mic0, jumps of either mic wrap out
        values, counts = np.unique(wrap(r[:100]), return_counts=True)
        fit, span = [0.0, values[counts.argmax()]], 100
        while span < 4 * len(r):  #start flat at the most common early offset, fit the drift near the line, widen in time
            residual = wrap(r - np.polyval(fit, n))
            keep = (np.abs(residual) <= 3) & (n < span)  #local first: drift makes side-peak copies overlap later
            if keep.sum() > 10:
                fit = np.polyfit(n[keep], np.polyval(fit, n[keep]) + residual[keep], 1)
            span *= 2
        line[:, m] = np.polyval(fit, n)
    d = direct - line  #mics on their line agree on this, up to whole jumps
    agree = (np.abs(wrap(d[:, :, None] - d[:, None, :])) <= 3).sum(axis=2)
    anchor = d[n, agree.argmax(axis=1)][:, None]  #per ping, the value most mics agree with
    jumps = np.round((d - anchor) / jump)
    trusted = np.abs(wrap(d - anchor)) <= 3
    #the anchor's own whole jumps change from ping to ping (other anchor mic, window start). Most mics keep
    #their jump count between pings, so the median change is the anchor's: count jumps from one reference.
    both = trusted[1:] & trusted[:-1]
    change = np.where(both, jumps[1:] - jumps[:-1], np.nan)
    shift = np.zeros(len(d) - 1)
    shift[both.any(axis=1)] = np.round(np.nanmedian(change[both.any(axis=1)], axis=1))
    frame = np.concatenate([[0.0], np.cumsum(shift)])[:, None]
    jumps -= frame
    for m in range(config.N_MICS):
        on = np.flatnonzero(trusted[:, m])
        if len(on) == 0:
            jumps[:, m] = 0
            continue
        #a jump lasts: median over 5 trusted pings drops noise peaks that land on the line by chance
        steady = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(jumps[on, m], 2, mode="edge"), 5), axis=1)
        jumps[:, m] = steady[np.maximum(np.searchsorted(on, n, side="right") - 1, 0)]  #untrusted: last trusted
    return np.round(anchor + line + jump * (jumps + frame)).astype(int)


def direct_templates(audio, direct):
    #audio [N, 7, n], direct [N, 7] -> float [7, L]: each mic's own direct chirp plus ringing, averaged over the pings.
    #ponytail: echoes that stay put (robot standing still) closer than about 1 m end up in the template and get
    #subtracted too. Fine for Spot's own legs; use templates from a moving recording if close obstacles go missing.
    length = len(TEMPLATE) + round(config.DIRECT_TEMPLATE_EXTRA_S * config.SAMPLE_RATE_HZ)
    total, count = np.zeros((config.N_MICS, length)), np.zeros(config.N_MICS)
    for ping, starts in zip(audio, direct):
        x = ping.astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        for mic, start in enumerate(starts):
            if 0 <= start <= x.shape[1] - length:
                total[mic] += x[mic, start:start + length]
                count[mic] += 1
    return total / np.maximum(count, 1)[:, None]


def session_templates(audio):
    #audio [N, 7, n] of one session (array or h5py dataset) -> (templates [7, L] and direct [N, 7] for ping_to_image,
    #% of pings per mic whose direct chirp lies on the session line: about 100 = sync works, low = that mic
    #hardly hears the direct chirp and gets its time from the line).
    #ponytail: whole session at once. The robot node can run it over its last ~100 pings.
    heads = audio[:, :, :round(config.DIRECT_SEARCH_S * config.SAMPLE_RATE_HZ) + len(TEMPLATE)
                  + round(config.DIRECT_TEMPLATE_EXTRA_S * config.SAMPLE_RATE_HZ)]  #only the direct chirp part
    direct = sync_session(np.stack([find_direct(h) for h in heads]))
    for _ in range(2):  #templates from the synced chirps, then find the chirps again with them
        templates = direct_templates(heads, direct)
        found = np.stack([find_direct(h, templates) for h in heads])
        direct = sync_session(found)
    return templates, direct, 100.0 * np.mean(np.abs(found - direct) <= 2, axis=0)


def ping_to_image(audio, temperature_c, templates=None, direct=None):
    #audio int16 [7, n], each starting less than DIRECT_SEARCH_S before the direct chirp.
    #templates, direct: per-mic direct chirps and this ping's synced direct-chirp samples [7] from session_templates.
    #None = shared TEMPLATE and this ping's strongest match, which often picks a side peak.
    #-> float32 [64, 512], log echo strength, 0 = image median (about the noise), so gain only shifts values.
    x = audio.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)  #remove DC offset
    if direct is None:
        direct = find_direct(x, templates)  #(7,) sample where the direct chirp starts
    direct = np.clip(direct, 0, x.shape[1] - 1)  #a lost packet near the window start can push it out

    for mic, start in enumerate(direct):  #subtract the best-fitting template copy at the direct chirp
        t = (TEMPLATE if templates is None else templates[mic])[:x.shape[1] - start]  #shorter if the window ends first
        segment = x[mic, start:start + len(t)]
        segment -= (segment @ t) / (t @ t) * t  #edits x in place
    signal = matched_filter(x)  #(7, n), echoes with the shared template

    sample = direct[:, None, None] + echo_delays(round(temperature_c, 1))  #(7, beams, 512)
    sample = np.minimum(sample, x.shape[1] - 1)  #beyond the window: cannot happen with 50 ms and 5 m
    signal = signal.astype(np.complex64)  #single precision: the gather is memory-bound, 2x faster, error ~1e-7
    beam = np.zeros(sample.shape[1:], np.complex64)  #(beams, 512)
    for mic, beams in enumerate(facing_beams()):  #only the facing mics: same sum, half the reads (Orin: 29 -> 6 ms)
        beam[beams] += signal[mic, sample[mic, beams]]

    strength = np.abs(beam).reshape(config.N_DIRECTIONS, config.BEAMS_PER_ROW, -1).max(axis=1) * RANGES_M**2  #strongest beam per row, undo spreading
    return np.log(strength / (np.median(strength) + 1e-12) + 1e-12).astype(np.float32)  #1e-12 avoids log(0)


def motion_compensate(images, poses):
    #images [K, 64, 512] newest ping first, poses [K, 3] odom (x m, y m, yaw rad) of each ping
    #-> the older images moved into the newest ping's frame, so a real wall sits in the same pixel in every ping
    #(leakage and ghosts do not). Turn = roll the rows, move = shift each row's ranges. NaN pose: unchanged.
    #ponytail: robot pose used as array pose (lever arm ignored, ~1-3 cm when turning) and far-field shift (exact past ~0.5 m)
    if not np.isfinite(poses).all():
        return images
    out = images.copy()
    angles = np.radians(config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS))
    bin_m = (config.RANGE_MAX_M - config.RANGE_MIN_M) / config.N_RANGE_BINS
    x0, y0, yaw0 = poses[0]
    for k in range(1, len(images)):
        dx, dy = poses[k, 0] - x0, poses[k, 1] - y0
        tx, ty = np.cos(yaw0) * dx + np.sin(yaw0) * dy, -np.sin(yaw0) * dx + np.cos(yaw0) * dy  #old position, newest frame
        turn = np.arctan2(np.sin(poses[k, 2] - yaw0), np.cos(poses[k, 2] - yaw0))
        image = np.roll(images[k], round(np.degrees(turn) / config.DIRECTION_STEP_DEG), axis=0)
        shift = np.round((tx * np.cos(angles) + ty * np.sin(angles)) / bin_m).astype(int)  #(64,) range change, bins
        cols = np.clip(np.arange(config.N_RANGE_BINS) - shift[:, None], 0, config.N_RANGE_BINS - 1)
        out[k] = np.take_along_axis(image, cols, axis=1)
    return out
