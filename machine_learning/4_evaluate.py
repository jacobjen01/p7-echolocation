#Step 4: score best.pt and a threshold baseline on TEST_LOCATIONS (rooms never used in training).
#Writes metrics.json and, if matplotlib is installed, plots/<location>_<n>.png and
#plots/top_view_<location>.png (one bird's-eye view per session) into the run folder.
import argparse
import json
import os

import h5py
import numpy as np
import torch

import config
from echo_ml import data, metrics, model, postprocess

N_PLOTS = 3  #example plots per test location
#Top view colours: light chart surface, ink, muted labels, hairline grid, model reports, blue ramp for probability
SURFACE, INK, MUTED, GRID, REPORT = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#eb6834"
BLUES = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
PROB_VMAX = 0.03  #range-bin probability drawn at full colour; a sharp echo puts 0.1-0.3 in one bin


def save_plots(run_dir, test_set, prediction, baseline_range):
    #Per test location a few pings: input image with target, and target / model / baseline per direction
    try:
        import matplotlib
        matplotlib.use("Agg")  #files only, no window
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skipping plots (pip install matplotlib)")
        return
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    directions = data.DIRECTIONS_DEG
    target_m = np.append(data.RANGES_M, np.nan)[test_set.target_bin]  #NaN = nothing
    model_m = np.where(prediction["valid"], prediction["range_m"], np.nan)
    extent = [config.RANGE_MIN_M, config.RANGE_MAX_M, directions[0] - 0.5, directions[-1] + 0.5]
    for location in np.unique(test_set.locations):
        indices = np.flatnonzero(test_set.locations == location)
        for n, i in enumerate(indices[np.linspace(0, len(indices) - 1, N_PLOTS).astype(int)]):
            fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
            left.imshow(test_set.images[i].astype(np.float32), aspect="auto", origin="lower", extent=extent)
            left.plot(target_m[i], directions, "w.", ms=2)  #target dots should sit on bright lines
            left.set(title="Input image, white = target", xlabel="range (m)", ylabel="direction (deg, + = left)")
            right.plot(target_m[i], directions, "k.", label="target (LiDAR)")
            right.plot(model_m[i], directions, "r.", label="model (valid only)")
            right.plot(baseline_range[i], directions, "bx", ms=3, label="baseline")
            right.set(title=f"{location}, ping {i}", xlabel="range (m)", xlim=extent[:2])
            right.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(os.path.join(run_dir, "plots", f"{location}_{n}.png"), dpi=100)
            plt.close(fig)
    print(f"Plots saved in {os.path.join(run_dir, 'plots')}")


def draw_top_view(ax, plt, lidar_r, lidar_a, probs, range_m, sigma_m, valid, title):
    #Bird's-eye view of one ping, robot at 0. Forward is up, left is left: screen x = -y, screen y = x.
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    theta = np.radians(data.DIRECTIONS_DEG)
    half = np.radians(config.DIRECTION_STEP_DEG) / 2
    t, r = np.meshgrid(np.append(theta - half, theta[-1] + half),
                       np.linspace(config.RANGE_MIN_M, config.RANGE_MAX_M, config.N_RANGE_BINS + 1), indexing="ij")
    ax.pcolormesh(-r * np.sin(t), r * np.cos(t), probs, cmap=LinearSegmentedColormap.from_list("p", BLUES),
                  norm=PowerNorm(0.5, 0, PROB_VMAX), shading="flat", rasterized=True)
    for d in range(1, int(config.RANGE_MAX_M) + 1):  #range rings, the last one is the range limit
        ax.add_patch(plt.Circle((0, 0), d, fill=False, color=MUTED if d == config.RANGE_MAX_M else GRID,
                                lw=0.8, ls="--" if d == config.RANGE_MAX_M else "-"))
        ax.text(d * 0.71 + 0.05, d * 0.71, f"{d} m", color=MUTED, fontsize=7)
    x, y = lidar_r * np.cos(lidar_a), lidar_r * np.sin(lidar_a)
    ax.scatter(-y, x, s=1.5, c=INK, linewidths=0, zorder=3)
    th, rr, s = theta[valid], range_m[valid], sigma_m[valid]
    ax.add_collection(LineCollection(np.stack([np.stack([-(rr - s) * np.sin(th), (rr - s) * np.cos(th)], 1),
                                               np.stack([-(rr + s) * np.sin(th), (rr + s) * np.cos(th)], 1)], 1),
                                     colors=REPORT, linewidths=2, zorder=4))
    ax.scatter(-rr * np.sin(th), rr * np.cos(th), s=22, c=REPORT, edgecolors=SURFACE, linewidths=1, zorder=5)
    ax.add_patch(plt.Circle((0, 0), 0.1065, fill=False, color=INK, lw=1, zorder=6))  #mic ring
    ax.arrow(0, 0, 0, 0.35, width=0.03, color=INK, zorder=6)  #forward
    lim = config.RANGE_MAX_M + 0.3
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
    ax.axis("off")
    ax.set_title(title, color=INK, fontsize=9, loc="left")


def save_top_views(run_dir, test_set, prediction, net, device):
    #Per location: one panel per session, its middle ping. Panel title: score of the whole session.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from matplotlib.lines import Line2D
    for location in np.unique(test_set.locations):
        sessions = sorted(np.unique(test_set.sessions[test_set.locations == location]))
        n_cols = min(4, len(sessions))
        n_rows = -(-len(sessions) // n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.4 * n_rows + 0.8), facecolor=SURFACE, squeeze=False)
        for ax in axes.flat[len(sessions):]:
            ax.axis("off")
        for ax, session in zip(axes.flat, sessions):
            pings = np.flatnonzero(test_set.sessions == session)
            i = pings[len(pings) // 2]
            with torch.no_grad():
                logits = net(test_set[i][0][None].to(device))
            probs = torch.softmax(logits.float(), dim=-1)[0, :, :-1].cpu().numpy()
            range_m, sigma_m, valid = (v[0].cpu().numpy() for v in postprocess.logits_to_scan(
                logits, config.RANGE_MIN_M, config.RANGE_MAX_M, config.SIGMA_REJECT_M, config.SIGMA_REJECT_PER_M))
            with h5py.File(os.path.join(config.SESSION_DIR, f"{session}.h5"), "r") as f:
                lidar_r, lidar_a = f["lidar_ranges"][i - pings[0]], f["lidar_angles"][i - pings[0]]
            m = metrics.scan_metrics(prediction["range_m"][pings], prediction["valid"][pings],
                                     test_set.target_bin[pings], test_set.mask[pings])
            draw_top_view(ax, plt, lidar_r, lidar_a, probs, range_m, sigma_m, valid,
                          f"{session}, ping {i - pings[0]}\nsession score {m['score_pct']:.0f}%, "
                          f"range error {m['range_error_cm']:.0f} cm")
        handles = [Line2D([], [], ls="", marker="o", ms=3, color=INK, label="LiDAR (truth)"),
                   Line2D([], [], color=REPORT, lw=2, marker="o", ms=6, mec=SURFACE, label="network report ± sigma"),
                   Line2D([], [], ls="", marker="s", ms=9, color=BLUES[3], label="network range probability (darker = surer)")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"Top view on {location}, never trained on. Robot at centre, forward up, one ping per position",
                     color=INK, fontsize=11, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        path = os.path.join(run_dir, "plots", f"top_view_{location}.png")
        fig.savefig(path, dpi=130, facecolor=SURFACE)
        plt.close(fig)
        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Step 4: evaluate a trained run.")
    parser.add_argument("run_dir", nargs="?", help="run folder (default: newest in config.RUNS_DIR)")
    parser.add_argument("--locations", nargs="+", default=config.TEST_LOCATIONS,
                        help="locations to score (default: TEST_LOCATIONS). With VAL_LOCATIONS the score is a bit "
                             "optimistic, they picked the best epoch")
    args = parser.parse_args()
    if not args.locations:
        raise SystemExit("TEST_LOCATIONS in config.py is empty: record a test place or pass --locations")
    config.TEST_LOCATIONS = args.locations
    device = model.choose_device()
    run_dir, net, checkpoint = model.load_run(args.run_dir, device)
    print(f"Run: {run_dir} (best epoch {checkpoint['epoch']})")
    test_set = data.EchoDataset(config.TEST_LOCATIONS)
    loader = torch.utils.data.DataLoader(test_set, batch_size=config.BATCH_SIZE)
    prediction = model.predict(net, loader, device)
    model_metrics = metrics.scan_metrics(prediction["range_m"], prediction["valid"],
                                         test_set.target_bin, test_set.mask)

    #Threshold chosen on validation data, never test data, same as the model
    val_set = data.EchoDataset(config.VAL_LOCATIONS)
    threshold = metrics.choose_baseline_threshold(val_set.images, val_set.target_bin, val_set.mask)
    baseline_range, baseline_valid = metrics.baseline_scan(test_set.images, threshold)
    baseline_metrics = metrics.scan_metrics(baseline_range, baseline_valid, test_set.target_bin, test_set.mask)
    #CFAR: adaptive threshold against the local echo level, its threshold also chosen on validation data
    cfar_threshold = metrics.choose_baseline_threshold(metrics.cfar_image(val_set.images), val_set.target_bin, val_set.mask)
    cfar_range, cfar_valid = metrics.baseline_scan(metrics.cfar_image(test_set.images), cfar_threshold)
    cfar_metrics = metrics.scan_metrics(cfar_range, cfar_valid, test_set.target_bin, test_set.mask)

    print(f"\nTest locations: {', '.join(config.TEST_LOCATIONS)} ({len(test_set)} pings)")
    print(f"{'metric':<22}{'model':>10}{'baseline':>10}{'cfar':>10}")
    for name in model_metrics:
        print(f"{name:<22}{model_metrics[name]:>10.2f}{baseline_metrics[name]:>10.2f}{cfar_metrics[name]:>10.2f}")
    print("Lower is better for range_error_cm, missed_obstacle_pct and false_alarm_pct.")

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump({"test_locations": config.TEST_LOCATIONS, "best_epoch": checkpoint["epoch"],
                   "model": model_metrics, "baseline": baseline_metrics,
                   "baseline_threshold": threshold, "cfar": cfar_metrics, "cfar_threshold": cfar_threshold}, f, indent=2)
    print(f"Saved {os.path.join(run_dir, 'metrics.json')}")
    save_plots(run_dir, test_set, prediction, np.where(baseline_valid, baseline_range, np.nan))
    save_top_views(run_dir, test_set, prediction, net, device)


if __name__ == "__main__":
    main()
