#!/usr/bin/env python3
#Tests the requirement: "After synchronisation the timing offset between any two microphone channels must be no more
#than one sample" (1 sample = 2.6 us = 0.9 mm of sound).
#Run in the container, after pip install rosbags:
#  python3 scripts/test_scripts/measure_sync.py <bag folder>
#
#The USB mics do not record in step, so the raw channels are far apart. That is expected and not judged: the script runs
#the pipeline's own sync (EchoScanner.sync + direct on the robot, session_templates in training) and judges what is left.
#
#How: all 7 mics are equally far from the speaker, so the direct chirp passes them at the same moment and marks the same
#time in every channel. The sync says at which sample of each channel that was. This script measures the moment again, to a fraction of a sample, by matching each mic's
#whole chirp with that mic's average chirp over the bag. Sync error = measured - sync, offset = difference between mics.
#
#What it cannot see: an offset that is the same for the whole bag. The direct chirp sounds different at each mic, so
#two mics cannot be compared directly to one sample. Each mic's usual error is therefore set to 0, in favour of the
#sync: FAIL means the requirement is broken, PASS only that the offsets stay constant within it.
import argparse
import json
import os
from pathlib import Path

import numpy as np
from measure_occupancy import AUDIO_GAP_S, REPO, register, stamp_s  #also finds the repo
from echo_core import config
from echo_core.frontend import RANGES_M, TEMPLATE, session_templates, speed_of_sound
from p7_echo_scan.scanner import HEAD, EchoScanner

LIMIT = 1.0  #samples
MARGIN_PCT, MARGIN_SAMPLES = 10, 0.5  #PASS = this close to what a perfect sync would score through the measurement noise
BAND_HZ = (25e3, 90e3)  #the chirp
BEFORE, AFTER = 100, len(TEMPLATE) + 280  #samples cut around the direct chirp
N_FFT, UP = 8192, 8  #UP: measured in steps of 1/8 sample
SEARCH = 450  #samples to each side: more than one lost USB packet (384)
MIN_MATCH = 0.5  #correlation with the mic's average chirp; below this the moment cannot be measured
KEEP = round(config.DIRECT_SEARCH_S * config.SAMPLE_RATE_HZ) + SEARCH + 2 * AFTER  #samples kept per ping
BINS = np.flatnonzero((np.fft.fftfreq(N_FFT, 1 / config.SAMPLE_RATE_HZ) > BAND_HZ[0])
                      & (np.fft.fftfreq(N_FFT, 1 / config.SAMPLE_RATE_HZ) < BAND_HZ[1]))


def read_pings(bag, model_dir):
    #The robot's own sync, ping by ping -> list of unbroken parts: (audio int16 [N, 7, KEEP], synced samples [N, 7])
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    typestore = get_typestore(Stores.ROS2_JAZZY)
    parts, scanner, last = [], None, None
    with Reader(Path(bag)) as reader:
        connections = [c for c in reader.connections if c.topic == "/recordings"]
        if not connections:
            raise SystemExit(f"{bag} has no /recordings")
        for c in connections:
            register(typestore, c)
        for c, _, raw in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(raw, c.msgtype)
            stamp = stamp_s(msg.header)
            if scanner is None or abs(stamp - last) > AUDIO_GAP_S:  #cut bag: the sync starts afresh
                scanner = EchoScanner(model_dir)
                parts.append(([], []))
            last = stamp
            scanner.add([r.first_sample for r in msg.recordings], [r.data for r in msg.recordings], stamp)
            while (chirp := scanner.next_chirp()) is not None:
                ping = scanner.sync(chirp)
                direct = scanner.direct()
                if direct is not None:
                    parts[-1][0].append(ping[:, :KEEP].copy())
                    parts[-1][1].append(direct)
    return [(np.array(a), np.array(d)) for a, d in parts if len(a) >= 100]


def spectra(audio, at, window=None):
    #One mic: audio [N, KEEP], chirp sample [N] -> spectrum of the chirp cut out there [N, BINS], unit energy
    starts = np.clip(at - BEFORE, 0, audio.shape[1] - BEFORE - AFTER)
    x = np.take_along_axis(audio, starts[:, None] + np.arange(BEFORE + AFTER), axis=1).astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    if window is not None:
        x = x * window
    s = np.fft.fft(x, N_FFT)[:, BINS]
    return s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9), starts + BEFORE


def lag(s, reference, search):
    #Delay of each chirp against the reference, samples, and their correlation (1 = same shape)
    reference = reference / np.linalg.norm(reference)
    k = np.arange(-search * UP, search * UP + 1)
    delays, match = np.empty(len(s)), np.empty(len(s))
    for i in range(0, len(s), 256):  #chunks keep the memory small
        full = np.zeros((len(s[i:i + 256]), N_FFT * UP), np.complex64)
        full[:, BINS] = s[i:i + 256] * reference.conj()
        c = np.fft.ifft(full, axis=1).real[:, k] * N_FFT * UP
        delays[i:i + 256], match[i:i + 256] = k[c.argmax(axis=1)] / UP, c.max(axis=1)
    return delays, match


def measure_arrival(audio, direct):
    #One mic -> measured chirp sample [N] (fractions), correlation [N], measurement noise (samples, standard deviation)
    n = len(audio)
    middle = slice(max(n // 2 - 25, 0), n // 2 + 25)  #start from 50 neighbouring pings, they agree with each other
    s, at = spectra(audio, direct)
    reference = s[middle].mean(axis=0)
    for search in (SEARCH, 12, 12):  #first find it, then sharpen the average and measure again
        delay, match = lag(s, reference, search)
        arrival = at + delay
        s, at = spectra(audio, np.round(arrival).astype(int))
        shift = np.exp(2j * np.pi * np.fft.fftfreq(N_FFT)[BINS] * (arrival - at)[:, None])  #line them up to the fraction
        good = match > MIN_MATCH
        reference = (s * shift)[good].mean(axis=0) if good.any() else reference
    delay, match = lag(s, reference, 12)
    arrival = at + delay
    #noise: first and second half of the chirp measured apart. The whole is about their mean, so half their difference
    half, good = np.arange(BEFORE + AFTER) < (BEFORE + AFTER) // 2, match > MIN_MATCH
    parts = []
    for window in (half, ~half):
        w, _ = spectra(audio, at, window)
        parts.append(lag(w, (w * shift)[good].mean(axis=0), 4)[0] if good.any() else np.full(n, np.nan))
    return arrival, match, float(np.std((parts[0] - parts[1])[good]) / 2)


def evaluate(arrival, usable, direct):
    #-> error [N, 7] with each mic's usual error set to 0 (NaN = not measurable), largest offset between two mics per ping [N]
    error = np.where(usable, arrival - direct, np.nan)
    #a shift of all mics together is no offset between them: take it out before finding each mic's usual error
    for _ in range(3):
        error = error - np.nanmedian(error, axis=1, keepdims=True)
        error = error - np.nanmedian(error, axis=0)
    return error, np.nanmax(error, axis=1) - np.nanmin(error, axis=1)


def perfect_sync(usable, noise):
    #What this script would report for a perfect sync: right to the nearest whole sample, seen through the measurement noise.
    #Even that is not 100 % within one sample, so a real sync is judged against it.
    rng = np.random.default_rng(0)
    error = rng.uniform(-0.5, 0.5, usable.shape) + rng.normal(size=usable.shape) * np.nan_to_num(noise)
    return evaluate(error, usable, np.zeros(usable.shape))


def describe(error, spread):
    pairs = [(a, b, float(np.nanpercentile(np.abs(error[:, a] - error[:, b]), 95))) for a in range(7) for b in range(a)]
    a, b, worst = max(pairs, key=lambda p: p[2])
    return {"pings": len(spread), "pings_within_limit_pct": 100 * float(np.mean(spread <= LIMIT)),
            "largest_offset_median": float(np.median(spread)), "largest_offset_95pct": float(np.percentile(spread, 95)),
            "largest_offset_max": float(spread.max()), "pings_within_samples_pct": {str(k): 100 * float(np.mean(spread <= k)) for k in (1, 1.5, 2, 3, 5, 10)},
            "pairs_within_limit_95pct_of_pings": sum(p[2] <= LIMIT for p in pairs), "pairs": len(pairs),
            "worst_pair": [f"mic{b}", f"mic{a}"], "worst_pair_offset_95pct": worst,
            "error_std_per_mic": np.nanstd(error, axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description="Is the offset between any two mics at most one sample after the sync?")
    parser.add_argument("bag")
    parser.add_argument("--model-dir", default=os.path.join(REPO, "models", "echo_unet"))
    parser.add_argument("--no-offline", action="store_true", help="only the robot's sync, not the training one (slower)")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = parser.parse_args()
    name = os.path.basename(os.path.normpath(args.bag))
    print(f"Replaying {name} ...", flush=True)
    parts = read_pings(args.bag, args.model_dir)
    if not parts:
        raise SystemExit("Fewer than 100 synced pings in a row: nothing to test")
    audio, live = np.concatenate([a for a, _ in parts]), np.concatenate([d for _, d in parts])
    syncs = {"robot (live)": live}
    if not args.no_offline:
        print("Running the offline sync ...", flush=True)
        syncs["training (offline)"] = np.concatenate([session_templates(a[:, :, :HEAD])[1] for a, _ in parts])
    print("Measuring the direct chirps ...", flush=True)
    measured = [measure_arrival(audio[:, m], live[:, m]) for m in range(config.N_MICS)]
    arrival, match = np.stack([a for a, _, _ in measured], axis=1), np.stack([c for _, c, _ in measured], axis=1)
    usable = match > MIN_MATCH
    enough = usable.sum(axis=1) >= 2
    noise = [x for _, _, x in measured]

    print(f"\n{name}: {len(audio)} pings in {len(parts)} unbroken part(s), {config.N_MICS} mics, limit {LIMIT:g} sample")
    print(f"Chirps that could be measured, per mic: {np.round(100 * usable.mean(axis=0)).astype(int)} %")
    print(f"Accuracy of this measurement, per mic:  {np.round(noise, 2)} samples (standard deviation)")
    raw = np.where(usable, arrival, np.nan)[enough]
    raw = np.nanmax(raw, axis=1) - np.nanmin(raw, axis=1)
    print(f"\nBEFORE the sync (expected, not judged): largest offset between two mics, median {np.median(raw):.0f}, max {raw.max():.0f} samples")
    print("AFTER the sync (judged):")
    ideal = describe(*perfect_sync(usable[enough], noise))
    print(f"A perfect sync (right to the nearest sample) would score here: {ideal['pings_within_limit_pct']:.0f}% of pings within {LIMIT:g} sample, "
          f"largest offset 95% {ideal['largest_offset_95pct']:.1f} samples")
    results = {}
    for sync, direct in syncs.items():
        error, spread = evaluate(arrival[enough], usable[enough], direct[enough])
        r = results[sync] = describe(error, spread)
        #worse than perfect by more than chance and noise explain
        verdict = "PASS" if (r["pings_within_limit_pct"] >= ideal["pings_within_limit_pct"] - MARGIN_PCT
                             and r["largest_offset_95pct"] <= ideal["largest_offset_95pct"] + MARGIN_SAMPLES) else "FAIL"
        r["verdict"] = verdict
        print(f"\n{sync} sync: {verdict}")
        print(f"  Pings where every pair of mics is within {LIMIT:g} sample: {r['pings_within_limit_pct']:.1f}%")
        print(f"  Largest offset between two mics, per ping: median {r['largest_offset_median']:.1f}, "
              f"95% {r['largest_offset_95pct']:.1f}, max {r['largest_offset_max']:.1f} samples")
        print("  Pings within " + ", ".join(f"{k} samples: {v:.0f}%" for k, v in r["pings_within_samples_pct"].items()))
        print(f"  Pairs within {LIMIT:g} sample in at least 95% of pings: {r['pairs_within_limit_95pct_of_pings']} of {r['pairs']}. "
              f"Worst pair {r['worst_pair'][0]}-{r['worst_pair'][1]}: {r['worst_pair_offset_95pct']:.1f} samples (95%)")
        print("  Mean error per mic over time (samples), all mics' shared shift removed:")
        starts = np.linspace(0, len(error), 9).astype(int)
        print("    pings          " + "".join(f"{f'mic{m}':>7}" for m in range(config.N_MICS)))
        for lo, hi in zip(starts[:-1], starts[1:]):
            print(f"    {f'{lo}-{hi - 1}':<15}" + "".join(f"{v:>7.1f}" for v in np.nanmean(error[lo:hi], axis=0)))

    #After the direct chirp: the clocks run on at their own speed, and a mic may lose a USB packet before the echo arrives
    echo_s = 2 * RANGES_M[-1] / speed_of_sound(20.0)
    drifts, lost, steps = [], 0, 0
    start = 0
    for a, _ in parts:
        relative = np.where(usable, arrival, np.nan)[start:start + len(a)]
        relative = relative - relative[:, :1]
        start += len(a)
        step = np.diff(relative, axis=0)
        jumps = np.round(step / config.USB_PACKET_SAMPLES)
        drifts.append(np.nanmean(np.where(jumps == 0, step, np.nan), axis=0))
        lost += int((np.nan_to_num(jumps) != 0).any(axis=1).sum())
        steps += len(step)
    drift = np.mean(drifts, axis=0) * 10 * echo_s  #10 pings per second
    print(f"\nWithin one ping, up to a {config.RANGE_MAX_M:g} m echo ({1000 * echo_s:.0f} ms): clock drift adds at most "
          f"{np.ptp(drift):.2f} samples between two mics.")
    print(f"Between {100 * lost / steps:.1f}% of neighbouring pings a mic jumped by whole USB packets ({config.USB_PACKET_SAMPLES} samples). "
          f"If that falls between chirp and echo\n(about {100 * 10 * echo_s:.0f}% of the time), that ping's echoes are off by "
          f"{config.USB_PACKET_SAMPLES} samples or more, whatever the sync does.")
    print("\nA constant offset between mics is not visible here and counts as 0, so the real offsets can only be larger.")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}_sync.json")
    with open(path, "w") as f:
        json.dump({"bag": name, "limit_samples": LIMIT, "measurement_noise_samples": noise, "usable_pct_per_mic": (100 * usable.mean(axis=0)).tolist(),
                   "before_sync_largest_offset_median": float(np.median(raw)), "perfect_sync": ideal, "syncs": results, "drift_within_ping_samples": float(np.ptp(drift)),
                   "ping_steps_with_packet_jump_pct": 100 * lost / steps}, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
