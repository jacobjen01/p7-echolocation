#Step 4: score best.pt and a threshold baseline on TEST_LOCATIONS (rooms never used in training).
#Writes metrics.json and, if matplotlib is installed, plots/<location>_<n>.png into the run folder.
import argparse
import json
import os

import numpy as np
import torch

import config
from echo_ml import data, metrics, model

N_PLOTS = 3  #example plots per test location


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
            left.imshow(data.beamformed_view(test_set.images[i:i + 1])[0], aspect="auto", origin="lower", extent=extent)
            left.plot(target_m[i], directions, "w.", ms=2)  #target dots should sit on bright lines
            left.set(title="Input image (per-mic: mean of mics), white = target", xlabel="range (m)", ylabel="direction (deg, + = left)")
            right.plot(target_m[i], directions, "k.", label="target (LiDAR)")
            right.plot(model_m[i], directions, "r.", label="model (valid only)")
            right.plot(baseline_range[i], directions, "bx", ms=3, label="baseline")
            right.set(title=f"{location}, ping {i}", xlabel="range (m)", xlim=extent[:2])
            right.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(os.path.join(run_dir, "plots", f"{location}_{n}.png"), dpi=100)
            plt.close(fig)
    print(f"Plots saved in {os.path.join(run_dir, 'plots')}")


def main():
    parser = argparse.ArgumentParser(description="Step 4: evaluate a trained run.")
    parser.add_argument("run_dir", nargs="?", help="run folder (default: newest in config.RUNS_DIR)")
    args = parser.parse_args()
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
    threshold = metrics.choose_baseline_threshold(data.beamformed_view(val_set.images), val_set.target_bin, val_set.mask)
    baseline_range, baseline_valid = metrics.baseline_scan(data.beamformed_view(test_set.images), threshold)
    baseline_metrics = metrics.scan_metrics(baseline_range, baseline_valid, test_set.target_bin, test_set.mask)

    print(f"\nTest locations: {', '.join(config.TEST_LOCATIONS)} ({len(test_set)} pings)")
    print(f"{'metric':<22}{'model':>10}{'baseline':>10}")
    for name in model_metrics:
        print(f"{name:<22}{model_metrics[name]:>10.2f}{baseline_metrics[name]:>10.2f}")
    print("Lower is better for range_error_cm, missed_obstacle_pct and false_alarm_pct.")

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump({"test_locations": config.TEST_LOCATIONS, "best_epoch": checkpoint["epoch"],
                   "model": model_metrics, "baseline": baseline_metrics,
                   "baseline_threshold": threshold}, f, indent=2)
    print(f"Saved {os.path.join(run_dir, 'metrics.json')}")
    save_plots(run_dir, test_set, prediction, np.where(baseline_valid, baseline_range, np.nan))


if __name__ == "__main__":
    main()
