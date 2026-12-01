#Paper figure: one real ping through the echo_core front-end.
#(a) band-passed audio, (b) matched-filter envelopes aligned on the direct chirp, (c) echo image + LiDAR, top view.
#python scripts/make_fig_ping_pipeline.py [session.h5] [ping] [out stem]   (default: fig/ping_pipeline .pdf/.png)
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import butter, sosfiltfilt

from echo_core import config
from echo_core.frontend import RANGES_M, matched_filter, ping_to_image, session_templates, speed_of_sound

SESSION = r"C:\data\sessions\standing_still_2_7.h5"  #A1, box room 1-2.5 m, all mics synced
PING = 300
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig", "ping_pipeline")

BLUE, RED, GREY, LIGHT = "#2166AC", "#B2182B", "#555555", "#DDDDDD"
SR = config.SAMPLE_RATE_HZ
T_MAX_MS = 30.0  #5 m echo at about 29 ms
RING_LABEL_DEG = -22.5 #(c) ring labels along this direction (+ = left of ahead), pick one clear of the LiDAR walls
IMG_PCT = (40, 99.5)  #(c) colour scale between these image percentiles. Walls show as the step up from the quiet inside

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "text.color": "black",
    "pdf.fonttype": 42,  #TrueType, IEEE PDF eXpress rejects Type 3
})


def load(session, ping):
    with h5py.File(session, "r") as f:
        temperature_c = float(f.attrs["temperature_c"])
        templates, direct, _ = session_templates(f["audio"])  #per-mic sync over the whole session
        audio = f["audio"][ping]
        lidar = f["lidar_angles"][ping], f["lidar_ranges"][ping]
    return audio, temperature_c, templates, direct[ping], lidar


def main(session=SESSION, ping=PING, out=OUT):
    audio, temperature_c, templates, direct, (lidar_a, lidar_r) = load(session, ping)
    c = speed_of_sound(temperature_c)
    x = audio.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)

    fig = plt.figure(figsize=(7.16, 2.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.04)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.72])
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2], projection="polar")

    #(a) raw audio, 20-80 kHz zero-phase band-pass as in scripts/plot_mics.py, each mic scaled to its own peak
    band = sosfiltfilt(butter(4, [20e3, 80e3], btype="bandpass", fs=SR, output="sos"), x)
    t_ms = np.arange(x.shape[1]) / SR * 1e3
    keep = t_ms <= T_MAX_MS
    for m in range(config.N_MICS):
        ax_a.plot(t_ms[keep], m + 0.45 * band[m, keep] / np.abs(band[m]).max(), color=BLUE, lw=0.6)
    ax_a.set(xlim=(0, T_MAX_MS), ylim=(-0.7, config.N_MICS - 0.3), xlabel="Time [ms]", ylabel="Microphone")
    ax_a.set_yticks(range(config.N_MICS))

    #(b) matched-filter envelope re each mic's direct peak (linear), shifted so the direct chirp is at t = 0
    env = np.abs(matched_filter(x))
    n = int(T_MAX_MS * 1e-3 * SR)
    pre = int(1e-3 * SR)  #1 ms before the direct chirp
    for m in range(config.N_MICS):
        seg = env[m, direct[m] - pre:direct[m] + n] / env[m, direct[m]]
        ax_b.plot((np.arange(len(seg)) - pre) / SR * 1e3, m + 0.9 * seg, color=BLUE, lw=0.6)
    ax_b.set(xlim=(-pre / SR * 1e3, T_MAX_MS), ylim=(-0.2, config.N_MICS), xlabel="Time after direct chirp [ms]")
    ax_b.set_yticks(range(config.N_MICS))
    top = ax_b.secondary_xaxis("top", functions=(lambda t: c * t * 1e-3 / 2, lambda r: 2 * r / c * 1e3))
    top.set_xlabel("Range [m]")
    top.set_xticks(range(6))
    top.spines["top"].set(linewidth=0.5, color=GREY)

    #(c) echo image, robot at centre, ahead (array +x) up, + angles to the left
    img = ping_to_image(audio, temperature_c, templates, direct)
    theta = np.radians(config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * (np.arange(config.N_DIRECTIONS + 1) - 0.5))
    r_edges = np.linspace(config.RANGE_MIN_M, config.RANGE_MAX_M, config.N_RANGE_BINS + 1)
    cmap = LinearSegmentedColormap.from_list("white_blue", ["#FFFFFF", BLUE])
    vmin, vmax = np.percentile(img, IMG_PCT)
    ax_c.pcolormesh(theta, r_edges, img.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
    ok = np.isfinite(lidar_r) & (lidar_r <= config.RANGE_MAX_M)
    ax_c.scatter(lidar_a[ok], lidar_r[ok], s=1.5, color=RED, linewidths=0, zorder=3)
    ax_c.plot(0, 0, marker=(3, 0, 0), ms=4, color="#333333", zorder=4)  #robot, pointing ahead
    ax_c.set_theta_zero_location("N")
    ax_c.set_rlim(0, config.RANGE_MAX_M)
    _, ring_labels = ax_c.set_rgrids(range(1, 6), angle=RING_LABEL_DEG, fontsize=7, color=GREY)
    for t in ring_labels:  #white halo, readable on the dark blue
        t.set_path_effects([patheffects.withStroke(linewidth=1.5, foreground="white")])
    ax_c.set_thetagrids(range(0, 360, 45), labels=[])
    ax_c.grid(color=LIGHT, lw=0.5)
    ax_c.spines["polar"].set(linewidth=0.5, color=GREY)
    ax_c.text(np.radians(RING_LABEL_DEG), 5.5, "Range [m]", ha="left", va="bottom", clip_on=False)  #just past the 5

    fig.canvas.draw()  #run the layout, then put the labels on one line at the top-left of each panel
    inv = fig.transFigure.inverted()
    top = max(inv.transform(ax.get_tightbbox().corners())[:, 1].max() for ax in (ax_a, ax_b, ax_c))
    for ax, label in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")):
        left = inv.transform(ax.get_tightbbox().corners())[:, 0].min()
        fig.text(left, top, label, fontweight="bold", ha="left", va="top")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext, dpi in (("pdf", 600), ("png", 300)):  #600 dpi: only the rasterized echo image
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    print(f"{out}.pdf/.png  T={temperature_c:.1f} C  c={c:.1f} m/s  colour {vmin:.2f}..{vmax:.2f} "
          f"= {20 / np.log(10) * vmin:.1f}..{20 / np.log(10) * vmax:.1f} dB re image median")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else SESSION, int(sys.argv[2]) if len(sys.argv) > 2 else PING,
         sys.argv[3] if len(sys.argv) > 3 else OUT)
