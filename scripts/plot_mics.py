#!/usr/bin/env python3
"""Plot a short window of raw audio from every mic in a ROS 2 bag, one row per mic.

Needs the workspace sourced so p7_interfaces can be imported:
  source install/setup.bash

Examples:
  plot_mics.py test_configs_rosbags/standing_still_1_1_cut            # first 0.3 s
  plot_mics.py <bag> --start 10                                       # 0.3 s starting 10 s in
  plot_mics.py <bag> -d 0.05 --start 10                               # zoom in on 50 ms
  plot_mics.py <bag> -o mics.png --show                               # also open a window
  plot_mics.py <bag> --bandpass                                       # 20-80 kHz, saves <bag name>_mics_filtered.png
"""
import argparse
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message

try:
    from p7_interfaces.msg import MicRecordings
except ImportError:
    sys.exit("Can't import p7_interfaces. Run:  source install/setup.bash")

FULL_SCALE = 32768.0  # int16
LINE_COLOR = "#2a6fbb"
INK = "#3d3d3a"
GRID = "#e4e2da"
BANDPASS_LOW_HZ = 20000.0
BANDPASS_HIGH_HZ = 80000.0
BANDPASS_ORDER = 4


def read_window(bag, topic, start_s, duration_s, rate):
    """Return {mic_id: (samples, n_missing)} for the requested window.

    Every mic is anchored at the first message inside the window, so the rows
    stay aligned to within one block. Samples are placed by first_sample, which
    means dropped blocks show up as NaN gaps instead of shifting later audio.
    """
    meta = rosbag2_py.Info().read_metadata(bag, "")
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag, storage_id=meta.storage_identifier),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    if topic not in {t.name for t in reader.get_all_topics_and_types()}:
        sys.exit(f"Topic {topic} not found in {bag}; pass --topic.")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    n_samples = int(round(duration_s * rate))
    window_start = None
    first_stamp = None
    anchors = {}
    out = {}
    while reader.has_next():
        _, raw, stamp = reader.read_next()
        if first_stamp is None:
            first_stamp = stamp
        if stamp < first_stamp + int(start_s * 1e9):
            continue
        if window_start is None:
            window_start = stamp
        # Small margin so blocks delivered late still land in the window.
        if stamp > window_start + int((duration_s + 0.5) * 1e9):
            break

        for rec in deserialize_message(raw, MicRecordings).recordings:
            if rec.mic_id not in out:
                out[rec.mic_id] = np.full(n_samples, np.nan)
                anchors[rec.mic_id] = rec.first_sample
            offset = int(rec.first_sample) - int(anchors[rec.mic_id])
            if offset >= n_samples or offset < 0:
                continue
            data = np.asarray(rec.data, dtype=np.float64)[:n_samples - offset]
            out[rec.mic_id][offset:offset + len(data)] = data / FULL_SCALE

    if not out:
        sys.exit(f"No {topic} messages from {start_s} s onwards in {bag}.")
    return {mic: (x, int(np.isnan(x).sum())) for mic, x in sorted(out.items())}


def bandpass(mics, rate):
    """Return mics with each signal band-pass filtered, in the same format as read_window.

    Uses zero-phase filtering so the timing between mics is preserved. Each
    continuous run of samples is filtered on its own so NaN gaps from dropped
    blocks don't spread. Runs too short to filter become NaN too.
    """
    from scipy.signal import butter, sosfiltfilt

    sos = butter(BANDPASS_ORDER, [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ], btype="bandpass", fs=rate, output="sos")
    # Upper bound on sosfiltfilt's default padding; shorter runs can make it raise ValueError.
    padlen = 3 * (2 * len(sos) + 1)

    out = {}
    for mic, (x, _) in mics.items():
        y = np.full(len(x), np.nan)
        valid = np.concatenate(([0], (~np.isnan(x)).astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(valid))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start > padlen:
                y[start:stop] = sosfiltfilt(sos, x[start:stop])
        out[mic] = (y, int(np.isnan(y).sum()))
    return out


def plot(mics, title, start_s, rate):
    import matplotlib.pyplot as plt

    plt.rcParams["agg.path.chunksize"] = 20000
    fig, axes = plt.subplots(
        len(mics), 1, figsize=(13, 1.5 * len(mics) + 1), sharex=True, sharey=True, squeeze=False,
    )
    axes = axes[:, 0]

    for ax, (mic, (x, missing)) in zip(axes, mics.items()):
        t = start_s + np.arange(len(x)) / rate
        ax.plot(t, x, color=LINE_COLOR, lw=0.4)
        ax.set_ylabel(mic, rotation=0, ha="right", va="center", color=INK, fontsize=11)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=9, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if missing:
            ax.text(0.995, 0.88, f"{missing} samples missing", transform=ax.transAxes,
                    ha="right", va="top", color=INK, fontsize=9)

    # All rows share one y scale, so loudness can be compared between mics.
    peak = max(np.nanmax(np.abs(x)) for x, _ in mics.values())
    axes[0].set_ylim(-peak * 1.05, peak * 1.05)
    axes[0].set_xlim(start_s, start_s + len(next(iter(mics.values()))[0]) / rate)
    axes[-1].set_xlabel("Time from start of bag audio (s)", color=INK)
    fig.supylabel("Amplitude (fraction of full scale)", color=INK, fontsize=11)
    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description="Plot raw audio from every mic in a bag.")
    p.add_argument("bag", help="bag directory")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the audio (default 0)")
    p.add_argument("-d", "--duration", type=float, default=0.3, help="seconds to plot (default 0.3)")
    p.add_argument("--rate", type=int, default=384000, help="sample rate in Hz (default 384000)")
    p.add_argument("--topic", default="/recordings")
    p.add_argument("-o", "--output", help="output image (default: <bag name>_mics.png)")
    p.add_argument("--show", action="store_true", help="open an interactive window too")
    p.add_argument("--bandpass", action="store_true",
                   help=f"band-pass filter {BANDPASS_LOW_HZ / 1000:g}-{BANDPASS_HIGH_HZ / 1000:g} kHz "
                        "and add _filtered to the output name")
    args = p.parse_args()

    bag = args.bag.rstrip("/")
    bag_name = os.path.basename(bag)
    mics = read_window(bag, args.topic, args.start, args.duration, args.rate)
    for mic, (x, missing) in mics.items():
        print(f"{mic}: {len(x) - missing} samples" + (f" ({missing} missing)" if missing else ""))

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    title = bag_name
    output = args.output or f"{bag_name}_mics.png"
    if args.bandpass:
        mics = bandpass(mics, args.rate)
        title += f" (band-pass {BANDPASS_LOW_HZ / 1000:g}-{BANDPASS_HIGH_HZ / 1000:g} kHz)"
        root, ext = os.path.splitext(output)
        output = f"{root}_filtered{ext}"

    fig = plot(mics, title, args.start, args.rate)
    fig.savefig(output, dpi=150)
    print(f"Saved {output}")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
