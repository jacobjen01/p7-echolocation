#!/usr/bin/env python3
"""
Compare audio amplitude per frequency between two rosbags (e.g. AudioMoth
medium gain vs high gain), per microphone.

Expects the custom message on /recordings:

    MicRecordings:  std_msgs/Header header
                    MicRecording[] recordings
    MicRecording:   string mic_id
                    string serial
                    uint64 first_sample
                    int16[] data

Works with ROS1 (.bag) and ROS2 (folder / .db3 / .mcap) bags via `rosbags`
(no ROS install needed):

    pip install rosbags numpy scipy matplotlib

Usage:
    python compare_gain.py medium_bag high_bag --rate 48000
    python compare_gain.py medium_bag high_bag --rate 48000 --mics mic_0 mic_2
    # If the bag doesn't embed the message definitions (older ROS2 .db3):
    python compare_gain.py medium_bag high_bag --rate 48000 --msg-package my_pkg
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import signal

try:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg
except ImportError:
    sys.exit("Install the reader first:  pip install rosbags")

FULL_SCALE = 32768.0  # int16

MIC_RECORDING_MSG = """string mic_id
string serial
uint64 first_sample
int16[] data
"""
MIC_RECORDINGS_MSG = """std_msgs/Header header
{pkg}/MicRecording[] recordings
"""


def make_typestore(pkg, ros1):
    """Typestore with the custom types registered (fallback when bag lacks defs)."""
    ts = get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.ROS2_HUMBLE)
    types = {}
    types.update(get_types_from_msg(MIC_RECORDING_MSG, f"{pkg}/msg/MicRecording"))
    types.update(get_types_from_msg(MIC_RECORDINGS_MSG.format(pkg=pkg),
                                    f"{pkg}/msg/MicRecordings"))
    ts.register(types)
    return ts


def read_bag(path, topic, msg_pkg):
    """Return {mic_id: (samples_float, info_dict)}."""
    path = Path(path)
    ros1 = path.suffix == ".bag"
    ts = (make_typestore(msg_pkg, ros1) if msg_pkg else
          get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.ROS2_HUMBLE))
    segs = defaultdict(list)    # mic_id -> [(first_sample, int16 array)]
    serials = {}
    with AnyReader([path], default_typestore=ts) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            print(f"Topics in {path}:")
            for c in reader.connections:
                print(f"  {c.topic:40s} {c.msgtype}")
            sys.exit(f"Topic {topic} not found; pass --topic.")
        # If the bag doesn't embed the custom msg definition, register it ourselves
        msgtype = conns[0].msgtype                      # e.g. p7_interfaces/msg/MicRecordings
        if msgtype not in reader.typestore.fielddefs:
            pkg = msgtype.split("/")[0]
            print(f"{path.name}: no definition for {msgtype} in bag, registering built-in one")
            fallback = make_typestore(pkg, ros1)
            reader.typestore.register({k: fallback.fielddefs[k] for k in
                                       (f"{pkg}/msg/MicRecording", f"{pkg}/msg/MicRecordings")})
        n_msgs = 0
        for c, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, c.msgtype)
            n_msgs += 1
            for rec in msg.recordings:
                segs[rec.mic_id].append((int(rec.first_sample), np.asarray(rec.data, dtype=np.int16)))
                serials[rec.mic_id] = rec.serial

    out = {}
    for mic, lst in segs.items():
        lst.sort(key=lambda s: s[0])
        # Drop duplicate chunks, detect gaps/overlaps via first_sample
        chunks, gaps, lost, expected = [], 0, 0, None
        for first, data in lst:
            if expected is not None and first < expected:
                # overlap / duplicate: keep only the new part
                data = data[expected - first:]
                first = expected
                if len(data) == 0:
                    continue
            if expected is not None and first > expected:
                gaps += 1
                lost += first - expected
            chunks.append(data)
            expected = first + len(data)
        x = np.concatenate(chunks).astype(np.float64) / FULL_SCALE
        out[mic] = (x, dict(serial=serials[mic], gaps=gaps, lost=lost, n_chunks=len(lst)))
    print(f"{path.name}: {n_msgs} msgs on {topic}, mics: {sorted(out)}")
    for mic in sorted(out):
        x, i = out[mic]
        print(f"  {mic:8s} serial={i['serial']}  {len(x)} samples"
              + (f"  ({i['gaps']} gaps, {i['lost']} samples missing)" if i["gaps"] else ""))
    return out


def level_line(name, x):
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    clip = np.mean(np.abs(x) >= 32767 / FULL_SCALE) * 100
    return (f"    {name:8s} RMS {20*np.log10(rms+1e-20):7.2f} dBFS | "
            f"peak {20*np.log10(peak+1e-20):6.2f} dBFS | clipped {clip:.3f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag_a", help="e.g. medium-gain bag")
    ap.add_argument("bag_b", help="e.g. high-gain bag")
    ap.add_argument("--topic", default="/recordings")
    ap.add_argument("--rate", type=float, required=True, help="sample rate (Hz), e.g. 48000")
    ap.add_argument("--mics", nargs="*", default=None, help="only these mic_ids")
    ap.add_argument("--msg-package", default=None,
                    help="package name of MicRecordings, only needed if the bag lacks msg definitions")
    ap.add_argument("--nfft", type=int, default=4096)
    ap.add_argument("--bands", type=int, default=12, help="number of bands in table")
    ap.add_argument("--labels", nargs=2, default=["medium", "high"])
    ap.add_argument("--plot", default="gain_comparison.png")
    args = ap.parse_args()
    fs = args.rate
    la, lb = args.labels

    A = read_bag(args.bag_a, args.topic, args.msg_package)
    B = read_bag(args.bag_b, args.topic, args.msg_package)
    mics = sorted(set(A) & set(B))
    if args.mics:
        mics = [m for m in mics if m in args.mics]
    only = (set(A) ^ set(B))
    if only:
        print(f"\nNote: mics only in one bag (skipped): {sorted(only)}")
    if not mics:
        sys.exit("No mic_ids in common between the two bags.")

    edges = np.geomspace(20, fs / 2, args.bands + 1)
    results = {}
    summary = []
    for mic in mics:
        xa, ia = A[mic]
        xb, ib = B[mic]
        print(f"\n=== {mic} ===")
        if ia["serial"] != ib["serial"]:
            print(f"    NOTE: different device serials ({ia['serial']} vs {ib['serial']})")
        print(level_line(la, xa))
        print(level_line(lb, xb))
        f, pa = signal.welch(xa, fs, nperseg=args.nfft)
        _, pb = signal.welch(xb, fs, nperseg=args.nfft)
        diff = 10*np.log10(pb+1e-30) - 10*np.log10(pa+1e-30)
        results[mic] = (f, pa, pb, diff)
        print(f"    {'band (Hz)':>19s} {la+' dB':>10s} {lb+' dB':>10s} {'diff dB':>9s}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (f >= lo) & (f < hi)
            if not m.any():
                continue
            a = 10*np.log10(pa[m].mean()+1e-30); b = 10*np.log10(pb[m].mean()+1e-30)
            print(f"    {lo:8.0f} - {hi:8.0f} {a:10.2f} {b:10.2f} {b-a:+9.2f}")
        sel = f > 20
        med = np.median(diff[sel])
        q1, q3 = np.percentile(diff[sel], [25, 75])
        print(f"    Median diff: {med:+.2f} dB  (IQR {q1:+.2f} .. {q3:+.2f})")
        summary.append((mic, med, q1, q3))

    print(f"\n=== Summary ({lb} − {la}, median over frequency) ===")
    for mic, med, q1, q3 in summary:
        print(f"  {mic:8s} {med:+6.2f} dB   IQR {q1:+.2f} .. {q3:+.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(mics)
        fig, axes = plt.subplots(n, 2, figsize=(13, 3.2 * n), squeeze=False, sharex=True)
        for row, mic in enumerate(mics):
            f, pa, pb, diff = results[mic]
            sel = f > 20
            ax1, ax2 = axes[row]
            ax1.semilogx(f[sel], 10*np.log10(pa[sel]+1e-30), label=la, lw=.8)
            ax1.semilogx(f[sel], 10*np.log10(pb[sel]+1e-30), label=lb, lw=.8)
            ax1.set_ylabel("PSD (dBFS/Hz)"); ax1.set_title(mic); ax1.legend()
            ax1.grid(True, which="both", alpha=.3)
            med = np.median(diff[sel])
            ax2.semilogx(f[sel], diff[sel], color="k", lw=.7)
            ax2.axhline(med, color="r", ls="--", label=f"median {med:+.1f} dB")
            ax2.set_ylabel(f"{lb} − {la} (dB)"); ax2.set_title(f"{mic}: difference")
            ax2.legend(); ax2.grid(True, which="both", alpha=.3)
        axes[-1][0].set_xlabel("Frequency (Hz)"); axes[-1][1].set_xlabel("Frequency (Hz)")
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print(f"\nPlot saved to {args.plot}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
