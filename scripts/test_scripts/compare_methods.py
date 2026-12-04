#!/usr/bin/env python3
#Network against classical ways of reading the same echo image, both scored against the LiDAR, direction by direction.
#Every method gets the same images (echo_core), so the difference is only how the image is read.
#Run in the container, after pip install rosbags:
#  python3 scripts/test_scripts/compare_methods.py <test bag> --tune <other bag>
#
#Classical methods, each with one threshold:
#  first echo      nearest range bin above the threshold
#  strongest echo  loudest range bin, if above the threshold
#  CFAR            nearest bin that stands out from its surroundings (radar's standard detector)
#Kept fair: they also may use the mean of the network's last 4 pings, may subtract the bag's average background (the
#rig's own echoes, noise growing with range), skip the first 0.35 m (the robot itself), and their settings are picked
#on the same score they are judged on. Picked twice: on the --tune bag (honest, as in use) and on the test bag itself
#(best case, better than they could do in use). Tune on a bag where the robot moves: standing still, the room itself
#is the background.
#A report is a hit within 10 cm + 5 cm per m of the LiDAR (HIT_TOLERANCE in machine_learning/config.py).
#The LiDAR sees through glass and sound does not: use bags without windows.
import argparse
import json
import os

import numpy as np
from measure_occupancy import BLOCKED_M, MAX_PAIR_GAP_S, REPO, pose_in_body, read_bag  #also finds the repo
from echo_core import config
from echo_core.frontend import RANGES_M

HIT_TOLERANCE_M, HIT_TOLERANCE_PER_M = 0.10, 0.05  #as in machine_learning/config.py
BLIND_FRACTION = 0.8  #directions with more LiDAR beams than this without return are not scored (same file)
CFAR_GUARD, CFAR_TRAIN = 5, 40  #range bins, as cfar_image in machine_learning/echo_ml/metrics.py
N_THRESHOLDS, N_LOW_THRESHOLDS = 60, 20
BLOCK_PINGS = 50  #bootstrap in blocks of 5 s: neighbouring pings are near-copies
FIRST_BIN = int(np.searchsorted(RANGES_M, BLOCKED_M))


def lidar_targets(scan, mount_yaw):
    #LiDAR scan -> nearest return per direction [64] (m, inf = nothing within 5 m), scored [64].
    #Same rules as make_targets in machine_learning/echo_ml/data.py. The LiDAR sits on the array's axis (URDF, cone mode).
    _, angle_min, step, _, r = scan
    degrees = np.degrees(angle_min + step * np.arange(len(r)) + mount_yaw)
    edge = config.DIRECTION_MIN_DEG - config.DIRECTION_STEP_DEG / 2
    direction = np.floor((degrees - edge) % 360 / config.DIRECTION_STEP_DEG).astype(int) % config.N_DIRECTIONS
    nearest = np.full(config.N_DIRECTIONS, np.inf)
    np.minimum.at(nearest, direction[~np.isnan(r)], r[~np.isnan(r)])
    empty = np.bincount(direction[np.isnan(r)], minlength=config.N_DIRECTIONS)
    beams = np.bincount(direction, minlength=config.N_DIRECTIONS)
    scored = (nearest >= BLOCKED_M) & (empty <= BLIND_FRACTION * beams)
    return np.where(nearest < config.RANGE_MAX_M, nearest, np.inf), scored


def cfar_image(images):
    #log of each bin's strength over the mean of CFAR_TRAIN bins each side, CFAR_GUARD bins next to it left out
    n = images.shape[-1]
    i = np.arange(n)
    a, b, c, d = (np.clip(i + k, 0, n) for k in (-CFAR_GUARD - CFAR_TRAIN, -CFAR_GUARD, CFAR_GUARD + 1, CFAR_GUARD + 1 + CFAR_TRAIN))
    amplitude = np.exp(images)
    total = np.concatenate([np.zeros(images.shape[:-1] + (1,), np.float32), np.cumsum(amplitude, axis=-1)], axis=-1)
    mean = (total[..., b] - total[..., a] + total[..., d] - total[..., c]) / np.maximum(b - a + d - c, 1)
    return np.log(amplitude / np.maximum(mean, 1e-12))


def load(bag, model_dir, threads):
    #-> dict: target, scored, network (ranges) [N, 64], images {pings averaged: [N, 64, 512]}
    print(f"Replaying {os.path.basename(os.path.normpath(bag))} ...", flush=True)
    stacks = []
    echo, lidar, _, transforms, body = read_bag(bag, model_dir, threads, stacks)
    yaw = pose_in_body(transforms, "laser", body)[2] - pose_in_body(transforms, "mic_array", body)[2]
    times = np.array([s[0] for s in lidar])
    target, scored, network, last, mean = [], [], [], [], []
    for (t, ranges, _), stack in zip(echo, stacks):
        j = int(np.abs(times - t).argmin())
        if abs(times[j] - t) > MAX_PAIR_GAP_S:
            continue
        for values, value in zip((target, scored), lidar_targets(lidar[j], yaw)):
            values.append(value)
        network.append(ranges)
        last.append(stack[0])
        mean.append(np.log(np.mean(np.exp(np.array(stack, np.float32)), axis=0)))  #the image is a log: average the strengths
    if not target:
        raise SystemExit(f"{bag}: no echo scan has a LiDAR scan at the same time")
    return {"target": np.array(target), "scored": np.array(scored), "network": np.array(network),
            "images": {1: np.array(last, np.float32), len(stacks[-1]): np.array(mean, np.float32)}}


BACKGROUNDS = {"none": None, "per range": (0, 1), "per pixel": 0}  #median over these axes (pings, directions) is subtracted


def prepare(data, pings, background):
    images, axis = data["images"][pings], BACKGROUNDS[background]
    return images if axis is None else images - np.median(images, axis=axis, keepdims=True)


class Reader:
    #One classical method on one set of images; read(threshold) -> ranges [N, 64], inf = nothing
    def __init__(self, method, images):
        images = cfar_image(images) if method == "CFAR" else images
        images = images[..., FIRST_BIN:]
        self.peak = images.max(axis=-1)
        if method == "strongest echo":
            self.index = images.argmax(axis=-1)
        else:  #running maximum: the first bin above any threshold is then a count, no new search per threshold
            self.index, self.running = None, np.maximum.accumulate(images, axis=-1)

    def read(self, threshold):
        index = self.index if self.index is not None else (self.running <= threshold).sum(axis=-1)
        return np.where(self.peak > threshold, RANGES_M[FIRST_BIN:][np.minimum(index, len(RANGES_M) - FIRST_BIN - 1)], np.inf)


METHODS = ("first echo", "strongest echo", "CFAR")


def thresholds(peaks):
    #From 0 (the typical background of every image) to reporting nearly nowhere. The low end matters: below the weakest
    #peak every direction reports, but "first echo" and CFAR still pick a nearer bin the lower the threshold is.
    low = np.linspace(0.0, max(float(peaks.min()), 0.0), N_LOW_THRESHOLDS, endpoint=False)
    return np.unique(np.concatenate([low, np.quantile(peaks, np.linspace(0.0, 0.995, N_THRESHOLDS))]))


def counts(ranges, data):
    #Per ping [N] numbers of: obstacles, reports, hits, right directions, scored directions, reports where there is nothing
    target, scored = data["target"], data["scored"]
    obstacle, report = scored & np.isfinite(target), scored & np.isfinite(ranges)
    with np.errstate(invalid="ignore"):
        hit = obstacle & report & (np.abs(ranges - target) <= HIT_TOLERANCE_M + HIT_TOLERANCE_PER_M * target)
    right = hit | (scored & ~obstacle & ~report)
    return {k: v.sum(axis=1) for k, v in (("obstacles", obstacle), ("reports", report), ("hits", hit), ("right", right),
                                          ("scored", scored), ("ghosts", report & ~obstacle))}


def ratio(a, b):
    return float(a) / float(b) if b else float("nan")


def summary(ranges, data):
    c = {k: int(v.sum()) for k, v in counts(ranges, data).items()}
    both = data["scored"] & np.isfinite(data["target"]) & np.isfinite(ranges)
    error = np.abs(ranges[both] - data["target"][both])
    return {"score_pct": 100 * ratio(c["hits"], c["obstacles"] + c["reports"] - c["hits"]),
            "found_pct": 100 * ratio(c["hits"], c["obstacles"]),
            "precision_pct": 100 * ratio(c["hits"], c["reports"]),
            "wrong_reports_per_scan": (c["reports"] - c["hits"]) / len(ranges),
            "wrong_directions_pct": 100 - 100 * ratio(c["right"], c["scored"]),
            "range_error_mean_cm": 100 * float(error.mean()) if len(error) else float("nan"),
            "range_error_median_cm": 100 * float(np.median(error)) if len(error) else float("nan")}


def sweep(method, data):
    #-> [(pings averaged, background, threshold, summary)] over thresholds that go from reporting nearly everywhere to nearly nowhere
    out = []
    for pings in data["images"]:
        for background in BACKGROUNDS:
            reader = Reader(method, prepare(data, pings, background))
            for threshold in thresholds(reader.peak[data["scored"]]):
                out.append((pings, background, float(threshold), summary(reader.read(threshold), data)))
    return out


def best(swept):
    return max(swept, key=lambda s: np.nan_to_num(s[3]["score_pct"]))[:3]


def tune(bags):
    #Settings per method with the best score over several bags together (list of load() results), one common threshold
    chosen = {}
    for method in METHODS:
        top = -1.0
        for pings in bags[0]["images"]:
            for background in BACKGROUNDS:
                readers = [Reader(method, prepare(d, pings, background)) for d in bags]
                peaks = np.concatenate([r.peak[d["scored"]] for r, d in zip(readers, bags)])
                for threshold in thresholds(peaks):
                    total = {}
                    for r, d in zip(readers, bags):
                        for k, v in counts(r.read(threshold), d).items():
                            total[k] = total.get(k, 0) + int(v.sum())
                    score = ratio(total["hits"], total["obstacles"] + total["reports"] - total["hits"])
                    if score > top:
                        top, chosen[method] = score, (pings, background, float(threshold))
    return chosen


def lower_pct(network, classical):
    return 100 * (classical - network) / classical if classical else float("nan")


def paired(a, b, data):
    #Per ping sums of both methods' range errors, and the number, over obstacle directions where both gave a range
    both = data["scored"] & np.isfinite(data["target"]) & np.isfinite(a) & np.isfinite(b)
    error = lambda r: np.where(both, np.abs(np.where(both, r, 0) - np.where(both, data["target"], 0)), 0).sum(axis=1)
    return error(a), error(b), both.sum(axis=1)


def interval(statistic, n):
    #95 % interval of statistic(ping indices) by redrawing blocks of pings
    starts = np.arange(0, n, BLOCK_PINGS)
    if len(starts) < 5:
        return float("nan"), float("nan")  #too short to say
    rng = np.random.default_rng(0)
    blocks = [np.arange(s, min(s + BLOCK_PINGS, n)) for s in starts]
    values = [statistic(np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))])) for _ in range(1000)]
    return tuple(float(v) for v in np.nanpercentile(values, [2.5, 97.5]))


def compare(network, classical, data):
    #Network against one classical result: how much lower is the error, with intervals
    n_counts, c_counts = counts(network, data), counts(classical, data)
    n_error, c_error, n_both = paired(network, classical, data)
    wrong = lambda i: lower_pct(1 - ratio(n_counts["right"][i].sum(), n_counts["scored"][i].sum()),
                                1 - ratio(c_counts["right"][i].sum(), c_counts["scored"][i].sum()))
    distance = lambda i: lower_pct(n_error[i].sum(), c_error[i].sum())
    every = np.arange(len(network))
    return {"wrong_directions_lower_pct": wrong(every), "wrong_directions_lower_95": interval(wrong, len(every)),
            "paired_directions": int(n_both.sum()),
            "paired_range_error_network_cm": 100 * ratio(n_error.sum(), n_both.sum()),
            "paired_range_error_classical_cm": 100 * ratio(c_error.sum(), n_both.sum()),
            "range_error_lower_pct": distance(every), "range_error_lower_95": interval(distance, len(every))}


def found_by_ring(ranges, data):
    out = []
    for lo in range(int(np.ceil(config.RANGE_MAX_M))):
        ring = {**data, "scored": data["scored"] & (data["target"] >= lo) & (data["target"] < lo + 1)}
        out.append(summary(ranges, ring)["found_pct"])
    return out


def main():
    parser = argparse.ArgumentParser(description="Network against classical reading of the echo image.")
    parser.add_argument("bag", help="test bag")
    parser.add_argument("--tune", nargs="+", help="other bags to pick the classical settings on (without it: only the best case)")
    parser.add_argument("--model-dir", default=os.path.join(REPO, "models", "echo_unet"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = parser.parse_args()
    if args.tune and os.path.realpath(args.bag) in map(os.path.realpath, args.tune):
        parser.error("--tune must not contain the test bag")
    chosen = tune([load(b, args.model_dir, args.threads) for b in args.tune]) if args.tune else {}
    report(args, chosen, load(args.bag, args.model_dir, args.threads))


def report(args, chosen, data):
    name = os.path.basename(os.path.normpath(args.bag))
    network = data["network"]
    ml = summary(network, data)
    rows, ranges, matched = {"network": ml}, {"network": network}, {}
    settings = {}
    for method in METHODS:
        swept = sweep(method, data)
        if method in chosen:  #the tuned threshold lies between two of this bag's: the best case must not miss it
            pings, background, threshold = chosen[method]
            swept.append((pings, background, threshold, summary(Reader(method, prepare(data, pings, background)).read(threshold), data)))
        for kind, setting in (("tuned", chosen.get(method)), ("best case", best(swept))):
            if setting:
                key = f"{method}, {kind}"
                settings[key] = dict(zip(("pings_averaged", "background", "threshold"), setting))
                ranges[key] = Reader(method, prepare(data, *setting[:2])).read(setting[2])
                rows[key] = summary(ranges[key], data)
        #most obstacles found with no more wrong reports than the network
        allowed = [s[3]["found_pct"] for s in swept if s[3]["wrong_reports_per_scan"] <= ml["wrong_reports_per_scan"]]
        matched[method] = max(allowed, default=float("nan"))

    n_scored, n_obstacles = int(data["scored"].sum()), int((data["scored"] & np.isfinite(data["target"])).sum())
    print(f"\n{name}: {len(network)} scans, {n_scored} scored directions, {n_obstacles} with an obstacle within "
          f"{config.RANGE_MAX_M:g} m" + (f". Thresholds tuned on {', '.join(os.path.basename(os.path.normpath(b)) for b in args.tune)}" if args.tune else ""))
    print(f"\n{'':<27}{'score':>8}{'found':>8}{'precision':>11}{'wrong reports':>15}{'wrong':>12}{'range error':>18}")
    print(f"{'':<27}{'':>8}{'':>8}{'':>11}{'per scan':>15}{'directions':>12}{'mean / median':>18}")
    for key, s in rows.items():
        error = f"{s['range_error_mean_cm']:.0f} / {s['range_error_median_cm']:.0f} cm"
        print(f"{key:<27}{s['score_pct']:>7.1f}%{s['found_pct']:>7.1f}%{s['precision_pct']:>10.1f}%{s['wrong_reports_per_scan']:>15.1f}"
              f"{s['wrong_directions_pct']:>11.1f}%{error:>18}")

    print("Classical settings: " + "; ".join(f"{k}: {v['pings_averaged']} ping(s), background {v['background']}" for k, v in settings.items()))

    print("\nHow much lower is the network's error? (negative = higher; [95 % interval])")
    print(f"{'against':<27}{'wrong directions':>26}{'range error, where both report':>40}")
    comparisons = {}
    for key in list(rows)[1:]:
        c = comparisons[key] = compare(network, ranges[key], data)
        a, b = c["wrong_directions_lower_95"], c["range_error_lower_95"]
        wrong = f"{c['wrong_directions_lower_pct']:.0f}% [{a[0]:.0f}, {a[1]:.0f}]"
        error = (f"{c['range_error_lower_pct']:.0f}% [{b[0]:.0f}, {b[1]:.0f}]  "
                 f"({c['paired_range_error_classical_cm']:.0f} -> {c['paired_range_error_network_cm']:.0f} cm)")
        print(f"{key:<27}{wrong:>26}{error:>40}")

    print(f"\nObstacles found with no more wrong reports than the network ({ml['wrong_reports_per_scan']:.1f} per scan): "
          f"network {ml['found_pct']:.1f}%, " + ", ".join(f"{m} {v:.1f}%" for m, v in matched.items()))

    rings = {key: found_by_ring(r, data) for key, r in ranges.items()}
    print(f"\n{'Obstacles found, by distance':<29}" + "".join(f"{f'{lo}-{lo + 1} m':>9}" for lo in range(len(rings['network']))))
    for key, values in rings.items():
        print(f"{key:<29}" + "".join(f"{v:>8.1f}%" for v in values))

    print("\nscore = hits / (obstacles + reports - hits), as score_pct in training: neither silence nor guessing helps.")
    print("found = obstacles reported at the right range. precision = reports that are right.")
    print("wrong directions = missed, reported at the wrong range, or reported where there is nothing.")
    print("range error in the first table covers only what each method reports, so a method that stays silent when unsure looks better.")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}_methods.json")
    with open(path, "w") as f:
        json.dump({"bag": name, "tune_bags": args.tune, "scans": len(network), "scored_directions": n_scored, "obstacles": n_obstacles,
                   "methods": rows, "settings": settings, "network_against": comparisons,
                   "found_pct_at_network_wrong_reports": {"network": ml["found_pct"], **matched}, "found_pct_by_ring": rings}, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
