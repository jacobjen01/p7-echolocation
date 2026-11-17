#!/usr/bin/env python3
"""Report clipping and relative sensitivity per mic across one or more ROS 2 bags.

Needs the workspace sourced so p7_interfaces can be imported:
  source install/setup.bash

Examples:
  check_mics.py test_configs_rosbags/standing_still_1_1_cut
  check_mics.py test_configs_rosbags/*_cut -o mic_report.png

Sensitivity is relative: each mic's level in each frequency band is compared
with the median mic in the same bag, then averaged over bags. This measures
sensitivity combined with where the mic is mounted and which way it points.
"spread" is how much a mic's offset changes between bags. "quiet" uses each
mic's quietest blocks, so it depends less on the loud direct chirp.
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
RAIL = 32767  # abs(sample) at or above this is sitting on the int16 limit
BAND_EDGES_HZ = np.arange(20000, 80001, 10000)
QUIET_PERCENTILE = 10
MIN_POWER = 1e-20  # keeps log10 finite for a dead mic

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = "#2a78d6"
DIVERGING = ["#184f95", "#f0efec", "#d03b3b"]


class Spectrum:
    """Band powers of a block, caching the window and FFT bin limits per block length."""

    def __init__(self, rate):
        self.rate = rate
        self.cache = {}

    def band_powers(self, x):
        n = len(x)
        if n not in self.cache:
            window = np.hanning(n)
            bins = np.ceil(BAND_EDGES_HZ * n / self.rate).astype(int)
            self.cache[n] = (window, np.sum(window ** 2), np.clip(bins, 0, n // 2 + 1))
        window, window_energy, bins = self.cache[n]
        power = 2.0 * np.abs(np.fft.rfft((x - x.mean()) * window)) ** 2 / (n * window_energy)
        cumulative = np.concatenate(([0.0], np.cumsum(power)))
        return np.diff(cumulative[bins])


def read_bag(bag, topic, rate, near_fraction):
    """Return {mic_id: stats} for one bag, with band powers kept per block."""
    meta = rosbag2_py.Info().read_metadata(bag, "")
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag, storage_id=meta.storage_identifier),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    if topic not in {t.name for t in reader.get_all_topics_and_types()}:
        sys.exit(f"Topic {topic} not found in {bag}; pass --topic.")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    spectrum = Spectrum(rate)
    near_limit = near_fraction * FULL_SCALE
    stats = {}
    while reader.has_next():
        _, raw, _ = reader.read_next()
        for rec in deserialize_message(raw, MicRecordings).recordings:
            samples = np.asarray(rec.data, dtype=np.int16)
            if samples.size == 0:
                continue
            s = stats.setdefault(rec.mic_id, {"n": 0, "peak": 0, "rail": 0, "near": 0, "blocks": []})
            magnitude = np.abs(samples.astype(np.int32))  # int16 can't hold abs(-32768)
            s["n"] += samples.size
            s["peak"] = max(s["peak"], int(magnitude.max()))
            s["rail"] += int(np.count_nonzero(magnitude >= RAIL))
            s["near"] += int(np.count_nonzero(magnitude >= near_limit))
            s["blocks"].append(spectrum.band_powers(samples / FULL_SCALE))

    if not stats:
        sys.exit(f"No audio on {topic} in {bag}.")
    for s in stats.values():
        s["blocks"] = np.vstack(s["blocks"])
    return stats


def db(power):
    return 10.0 * np.log10(np.maximum(power, MIN_POWER))


def relative_levels(per_bag, mics):
    """Return dB offsets from the median mic, shaped (bags, mics, bands + total + quiet)."""
    n_bands = len(BAND_EDGES_HZ) - 1
    levels = np.full((len(per_bag), len(mics), n_bands + 2), np.nan)
    for b, stats in enumerate(per_bag):
        for m, mic in enumerate(mics):
            if mic not in stats:
                continue
            blocks = stats[mic]["blocks"]
            total = blocks.sum(axis=1)
            levels[b, m, :n_bands] = db(blocks.mean(axis=0))
            levels[b, m, n_bands] = db(total.mean())
            levels[b, m, n_bands + 1] = db(np.percentile(total, QUIET_PERCENTILE))
    return levels - np.nanmedian(levels, axis=1, keepdims=True)


def clipping_totals(per_bag, bag_names, mics):
    totals = {}
    for mic in mics:
        present = [(name, stats[mic]) for name, stats in zip(bag_names, per_bag) if mic in stats]
        worst_name, worst = max(present, key=lambda item: item[1]["peak"])
        totals[mic] = {
            "n": sum(s["n"] for _, s in present),
            "peak": worst["peak"],
            "rail": sum(s["rail"] for _, s in present),
            "near": sum(s["near"] for _, s in present),
            "worst_bag": worst_name,
        }
    return totals


def print_clipping_by_bag(mics, per_bag, bag_names):
    print("\nSamples at the int16 limit, by bag")
    width = max(len(name) for name in bag_names)
    print(f"{'bag':<{width}}" + "".join(f"{mic:>9}" for mic in mics))
    for name, stats in zip(bag_names, per_bag):
        print(f"{name:<{width}}" + "".join(f"{stats[mic]['rail'] if mic in stats else '-':>9}" for mic in mics))


def print_report(mics, totals, mean, spread, band_labels, near_fraction):
    n_bands = len(band_labels)
    near_label = f">={near_fraction * 100:g}% FS"

    print("\nClipping")
    print(f"{'mic':<8}{'samples':>13}{'peak %FS':>10}{'at limit':>10}{near_label:>11}  loudest bag")
    for mic in mics:
        t = totals[mic]
        print(f"{mic:<8}{t['n']:>13}{100 * t['peak'] / FULL_SCALE:>10.1f}"
              f"{t['rail']:>10}{t['near']:>11}  {t['worst_bag']}")

    print(f"\nSensitivity, {band_labels[0].split('-')[0]}-{band_labels[-1].split('-')[1]} kHz "
          "(dB relative to the median mic)")
    print(f"{'mic':<8}{'offset':>9}{'spread':>9}{'quiet':>9}{'multiply by':>13}")
    for m, mic in enumerate(mics):
        offset = mean[m, n_bands]
        print(f"{mic:<8}{offset:>+9.1f}{spread[m, n_bands]:>9.1f}{mean[m, n_bands + 1]:>+9.1f}"
              f"{10 ** (-offset / 20):>13.3f}")

    print("\nOffset by band in kHz (dB relative to the median mic)")
    print(f"{'mic':<8}" + "".join(f"{label:>8}" for label in band_labels))
    for m, mic in enumerate(mics):
        print(f"{mic:<8}" + "".join(f"{mean[m, b]:>+8.1f}" for b in range(n_bands)))


def clipping_summary(mics, totals):
    clipped = [f"{mic} ({totals[mic]['rail']})" for mic in mics if totals[mic]["rail"]]
    loudest = max(mics, key=lambda mic: totals[mic]["peak"])
    peak = 100 * totals[loudest]["peak"] / FULL_SCALE
    first = "Samples at the int16 limit: " + (", ".join(clipped) if clipped else "none")
    return f"{first}.  Highest peak: {loudest} at {peak:.1f}% of full scale."


def plot(mics, offsets, mean, band_labels, summary, n_bags):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    n_bands = len(band_labels)
    y = np.arange(len(mics))
    fig, (heat_ax, dot_ax) = plt.subplots(
        1, 2, figsize=(13, 0.55 * len(mics) + 2.6), sharey=True, facecolor=SURFACE,
        gridspec_kw={"width_ratios": [3, 2]},
    )

    grid = mean[:, :n_bands]
    limit = max(1.0, float(np.nanmax(np.abs(grid))))
    cmap = LinearSegmentedColormap.from_list("offset", DIVERGING)
    image = heat_ax.imshow(grid, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (row, col), value in np.ndenumerate(grid):
        color = "#ffffff" if abs(value) > 0.65 * limit else INK
        heat_ax.text(col, row, f"{value:+.1f}", ha="center", va="center", color=color, fontsize=10)
    heat_ax.set_xticks(range(n_bands), band_labels)
    heat_ax.set_yticks(y, mics)
    heat_ax.set_xlabel("Frequency band (kHz)", color=INK_SECONDARY)
    heat_ax.set_title("Offset by band (dB vs median mic)", loc="left", color=INK, fontsize=11)
    colorbar = fig.colorbar(image, ax=heat_ax, fraction=0.04, pad=0.02)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)

    total = offsets[:, :, n_bands]
    dot_ax.axvline(0, color=BASELINE, lw=1, zorder=1)
    for m in y:
        dot_ax.scatter(total[:, m], np.full(total.shape[0], m), s=36, color=SERIES, alpha=0.55,
                       linewidths=0, zorder=2)
        dot_ax.plot([mean[m, n_bands]] * 2, [m - 0.3, m + 0.3], color=INK, lw=2, zorder=3)
    dot_ax.grid(True, axis="x", color=GRID, lw=0.6)
    dot_ax.set_axisbelow(True)
    dot_ax.set_xlabel("dB vs median mic", color=INK_SECONDARY)
    span = f"{band_labels[0].split('-')[0]}-{band_labels[-1].split('-')[1]} kHz"
    dot_ax.set_title(f"Consistency between bags, {span}", loc="left", color=INK, fontsize=11)
    dot_ax.legend(
        handles=[
            Line2D([], [], marker="o", color="none", markerfacecolor=SERIES, markeredgecolor="none",
                   alpha=0.55, markersize=7, label="One bag"),
            Line2D([], [], color=INK, lw=2, label="Mean"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, labelcolor=INK_SECONDARY,
    )

    for ax in (heat_ax, dot_ax):
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=INK_SECONDARY, labelsize=10, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    heat_ax.set_ylim(len(mics) - 0.5, -0.5)

    fig.suptitle(f"Relative mic sensitivity, {n_bags} bag{'s' if n_bags != 1 else ''}",
                 color=INK, fontsize=14, x=0.01, ha="left")
    fig.text(0.01, 0.91, summary, color=INK_SECONDARY, fontsize=10, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def main():
    p = argparse.ArgumentParser(description="Report clipping and relative sensitivity per mic.")
    p.add_argument("bags", nargs="+", help="bag directories")
    p.add_argument("--rate", type=int, default=384000, help="sample rate in Hz (default 384000)")
    p.add_argument("--topic", default="/recordings")
    p.add_argument("--near", type=float, default=0.95,
                   help="count samples at or above this fraction of full scale (default 0.95)")
    p.add_argument("-o", "--output", default="mic_report.png", help="output image (default mic_report.png)")
    args = p.parse_args()

    bags = [bag.rstrip("/") for bag in args.bags]
    bag_names = [os.path.basename(bag) for bag in bags]
    per_bag = []
    for i, (bag, name) in enumerate(zip(bags, bag_names), 1):
        print(f"[{i}/{len(bags)}] {name}", flush=True)
        per_bag.append(read_bag(bag, args.topic, args.rate, args.near))

    mics = sorted({mic for stats in per_bag for mic in stats})
    offsets = relative_levels(per_bag, mics)
    mean = np.nanmean(offsets, axis=0)
    spread = np.nanstd(offsets, axis=0)
    totals = clipping_totals(per_bag, bag_names, mics)
    band_labels = [f"{low // 1000}-{high // 1000}" for low, high in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])]
    print_report(mics, totals, mean, spread, band_labels, args.near)
    print_clipping_by_bag(mics, per_bag, bag_names)

    import matplotlib
    matplotlib.use("Agg")
    fig = plot(mics, offsets, mean, band_labels, clipping_summary(mics, totals), len(bags))
    fig.savefig(args.output, dpi=150, facecolor=SURFACE)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
