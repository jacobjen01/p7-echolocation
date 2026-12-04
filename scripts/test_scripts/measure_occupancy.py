#!/usr/bin/env python3
#Occupancy grid (10 cm cells) from the echo scans of a bag, scored cell by cell against a grid from the LiDAR.
#Same code as the robot: EchoScanner makes the scans, EchoGrid (the /echo_map node) makes the map.
#The bag needs /recordings, /scan, /odom and /tf_static. Run in the container, after pip install rosbags:
#  python3 scripts/test_scripts/measure_occupancy.py <bag folder> [--out <folder>]
#
#  TP  echo says occupied, LiDAR says occupied        FP  echo says occupied, LiDAR says free
#  FN  LiDAR says occupied, echo does not             TN  LiDAR says free, echo does not say occupied
#Cells the LiDAR never saw have no truth: not in TP/FP/FN/TN, but counted and printed.
#The LiDAR sees through glass and sound does not: use bags without windows (<bag>_no_windows).
#Both maps use the same odometry, so this scores the sensing, not the localisation.
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(REPO, "echo_core")):  #go up to the repo root, so the script can be moved around in it
    if REPO == os.path.dirname(REPO):
        raise SystemExit("Repo root not found: keep this script somewhere inside the repo")
    REPO = os.path.dirname(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, "src", "p7_echo_scan")]
from echo_core import config  # noqa: E402
from p7_echo_scan.mapping import EchoGrid  # noqa: E402
from p7_echo_scan.scanner import EchoScanner  # noqa: E402

MAX_PAIR_GAP_S = 0.06  #a ping needs a LiDAR scan this close in time (as in machine_learning/config.py)
AUDIO_GAP_S = 0.5  #longer hole in the audio (cut bag): start the scanner afresh
BLOCKED_M = 0.35  #closer LiDAR returns are the robot itself (as in machine_learning/config.py)
MIN_LIDAR_SCANS = 3  #a cell needs this many LiDAR scans before it counts as truth
LIDAR_OCCUPIED = 0.5  #occupied if at least this share of the scans that saw the cell hit something in it
THRESHOLDS = (50, 65, 80, 90)  #echo map: occupied above this probability, %


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def pose_in_body(transforms, frame, body):
    #/tf_static -> (x, y, yaw) of frame in the odometry's child frame
    parent = {t.child_frame_id: t for t in transforms}
    x, y, yaw = 0.0, 0.0, 0.0
    while frame != body:
        if frame not in parent:
            raise SystemExit(f"/tf_static has no chain from '{body}' to the sensor, it stops at '{frame}'")
        t = parent[frame].transform
        a = yaw_of(t.rotation)
        x, y = (t.translation.x + math.cos(a) * x - math.sin(a) * y, t.translation.y + math.sin(a) * x + math.cos(a) * y)
        yaw += a
        frame = parent[frame].header.frame_id
    return x, y, yaw


def register(typestore, connection):
    #Make the typestore know the connection's message type
    from rosbags.typesys import get_types_from_msg
    if connection.msgtype in typestore.fielddefs:
        return
    if connection.msgdef.data:
        typestore.register(get_types_from_msg(connection.msgdef.data, connection.msgtype))
        return
    #bags exported by annotate_windows.py lack the definitions of our own messages: take them from the repo
    for path in Path(REPO, "src", "p7_interfaces", "msg").glob("MicRecording*.msg"):
        typestore.register(get_types_from_msg(path.read_text(), f"p7_interfaces/msg/{path.stem}"))


def read_bag(bag, model_dir, threads, stacks=None):
    #-> echo scans (time, range [64], sigma [64]), LiDAR scans, odometry [M, 4] (time, x, y, yaw), static transforms, body frame
    #stacks: a list to also collect each echo scan's network input, float16 [pings, 64, 512], newest ping first (compare_methods.py)
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    typestore = get_typestore(Stores.ROS2_JAZZY)
    echo, lidar, odom, transforms, body = [], [], [], [], None
    scanner, last_stamp, temperature_c = None, None, 20.0
    with Reader(Path(bag)) as reader:
        topics = {"/recordings", "/scan", "/odom", "/tf_static", "/temperature"}
        connections = [c for c in reader.connections if c.topic in topics]
        missing = topics - {"/temperature"} - {c.topic for c in connections if c.msgcount}
        if missing:
            raise SystemExit(f"{bag} has no {', '.join(sorted(missing))}: cannot be scored")
        for c in connections:
            register(typestore, c)
        for c, _, raw in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(raw, c.msgtype)
            if c.topic == "/temperature":
                temperature_c = msg.temperature
            elif c.topic == "/tf_static":
                transforms += msg.transforms
            elif c.topic == "/odom":
                p = msg.pose.pose
                body = msg.child_frame_id
                odom.append((stamp_s(msg.header), p.position.x, p.position.y, yaw_of(p.orientation)))
            elif c.topic == "/scan":
                r = np.asarray(msg.ranges, dtype=np.float32)
                r = np.where((r >= msg.range_min) & (r <= msg.range_max), r, np.nan)
                r[r < BLOCKED_M] = -np.inf  #the robot itself: not finite either, but not the same as no return
                lidar.append((stamp_s(msg.header), msg.angle_min, msg.angle_increment, msg.time_increment, r))
            else:
                stamp = stamp_s(msg.header)
                if scanner is None or abs(stamp - last_stamp) > AUDIO_GAP_S:
                    scanner = EchoScanner(model_dir, threads)
                last_stamp = stamp
                scanner.add([r.first_sample for r in msg.recordings], [r.data for r in msg.recordings], stamp)
                while (chirp := scanner.next_chirp()) is not None:
                    ping = scanner.sync(chirp)
                    direct = scanner.direct()
                    if direct is not None:
                        echo.append((scanner.chirp_time(chirp), *scanner.scan(ping, direct, temperature_c)))
                        if stacks is not None:
                            stacks.append([image.astype(np.float16) for image in scanner.images])
                        if len(echo) % 500 == 0:
                            print(f"  {len(echo)} echo scans", flush=True)
    odom = np.array(sorted(odom))
    odom[:, 3] = np.unwrap(odom[:, 3])  #so it can be interpolated
    return echo, sorted(lidar, key=lambda s: s[0]), odom, transforms, body


def sensor_pose(odom, t, mount):
    #Pose (x, y, yaw) of a sensor in the odom frame at time(s) t
    x, y, yaw = (np.interp(t, odom[:, 0], odom[:, k]) for k in (1, 2, 3))
    mx, my, myaw = mount
    return x + np.cos(yaw) * mx - np.sin(yaw) * my, y + np.sin(yaw) * mx + np.cos(yaw) * my, yaw + myaw


class LidarGrid:
    #Truth: per cell, in how many scans a beam ended in it (hits) or passed through it (passes). Same cells as the echo grid.
    def __init__(self, grid):
        self.grid = grid
        self.hits = np.zeros(grid.n * grid.n, np.int32)
        self.passes = np.zeros(grid.n * grid.n, np.int32)
        self.nearest = np.full(grid.n * grid.n, np.inf)  #closest distance from which the LiDAR saw the cell, m

    def add_scan(self, scan, odom, mount):
        t, angle_min, step, dt, r = scan
        beams = np.flatnonzero(np.isfinite(r))  #no return = unknown, not free: glass and black things give none
        r = r[beams].astype(np.float64)
        #Each beam from where the robot was at that moment: a sweep takes 0.1 s. The driver stores the beams last first
        #(sllidar_node.cpp, reverse_data). Sweep centred on the stamp: sharpest walls on continuous_69_1 (tried +-0.3 s)
        x0, y0, yaw = sensor_pose(odom, t + dt * (len(scan[4]) / 2 - beams), mount)
        a = yaw + angle_min + step * beams
        res, reach = self.grid.res, config.RANGE_MAX_M
        d = np.arange(BLOCKED_M, reach, res / 2)
        i, j = np.nonzero(d[None, :] < (r - res)[:, None])  #free up to one cell before the hit
        passed, ok = self.grid.cells(x0[i] + d[j] * np.cos(a[i]), y0[i] + d[j] * np.sin(a[i]))
        passed = passed[ok]
        np.minimum.at(self.nearest, passed, d[j][ok])
        near = r <= reach  #the echo scan cannot report further
        hit, ok = self.grid.cells((x0 + r * np.cos(a))[near], (y0 + r * np.sin(a))[near])
        np.minimum.at(self.nearest, hit[ok], r[near][ok])
        hit = np.unique(hit[ok])
        self.hits[hit] += 1
        self.passes[np.setdiff1d(passed, hit)] += 1  #once per scan; a hit wins over a pass, as in EchoGrid

    def truth(self):
        #-> occupied, free: bool [n, n], neither = unknown
        seen = self.hits + self.passes
        known = seen >= MIN_LIDAR_SCANS
        occupied = known & (self.hits >= LIDAR_OCCUPIED * seen)
        shape = (self.grid.n, self.grid.n)
        return occupied.reshape(shape), (known & ~occupied).reshape(shape)


    def distance(self):
        #-> [n, n] m. Cells never seen take their nearest neighbour's, so an echo cell just behind a wall has a distance too
        own = self.nearest.reshape(self.grid.n, self.grid.n)
        around = np.min([np.roll(own, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
        return np.where(np.isfinite(own), own, around)


def grow(cells, by):
    #Cells within `by` cells (square neighbourhood) of a True cell
    out = cells.copy()
    for dy in range(-by, by + 1):
        for dx in range(-by, by + 1):
            out |= np.roll(cells, (dy, dx), (0, 1))  #the grid has an empty border, nothing wraps round
    return out


def score(echo, occupied, free, tolerance, area=True):
    #area: bool [n, n], only these cells are counted (neighbours outside it still count for the tolerance)
    #tolerance (cells): an echo cell this close to a LiDAR-occupied cell is right, a LiDAR cell this close to an echo cell is found
    near_truth = grow(occupied, tolerance)
    found = occupied & grow(echo, tolerance) & area
    tp_echo = echo & near_truth & area  #echo cells that are right (tolerance 0: the same cells as `found`)
    fp = echo & free & ~near_truth & area
    tn = free & ~echo & area
    percent = lambda a, b: 100.0 * float(a) / float(b) if b else float("nan")
    n_unknown = int((echo & ~occupied & ~free & ~near_truth & area).sum())
    return {"TP": int(found.sum()), "FP": int(fp.sum()), "FN": int((occupied & area & ~found).sum()), "TN": int(tn.sum()),
            "true_positive_rate_pct": percent(found.sum(), (occupied & area).sum()),
            "false_positive_rate_pct": percent(fp.sum(), fp.sum() + tn.sum()),
            "precision_pct": percent(tp_echo.sum(), tp_echo.sum() + fp.sum()),
            "echo_occupied_without_truth": n_unknown}


def build_maps(echo, lidar, odom, transforms, body, cell_m):
    mic = pose_in_body(transforms, "mic_array", body)
    laser = pose_in_body(transforms, "laser", body)
    #only pings with a LiDAR scan and odometry at the same time, so both maps saw the same places
    lidar_t = np.array([s[0] for s in lidar])
    pairs = []
    for e in echo:
        j = int(np.abs(lidar_t - e[0]).argmin())
        if abs(lidar_t[j] - e[0]) <= MAX_PAIR_GAP_S and np.abs(odom[:, 0] - e[0]).min() <= 0.2:
            pairs.append((e, j))
    if not pairs:
        raise SystemExit("No echo scan has a LiDAR scan and odometry at the same time")
    poses = [sensor_pose(odom, e[0], mic) for e, _ in pairs]
    centre = np.round((np.min(poses, axis=0) + np.max(poses, axis=0))[:2] / 2)  #EchoGrid is centred on 0: shift the odometry
    odom = odom - [0, centre[0], centre[1], 0]
    size = 2 * (np.abs(np.array(poses)[:, :2] - centre).max() + config.RANGE_MAX_M + 1)
    grid = EchoGrid(2 * cell_m * math.ceil(size / cell_m / 2), cell_m)
    truth = LidarGrid(grid)
    angles = np.radians(config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS))
    for e, _ in pairs:
        grid.add_scan(*sensor_pose(odom, e[0], mic), angles, e[1], e[2], config.RANGE_MIN_M)
    for j in sorted({j for _, j in pairs}):
        truth.add_scan(lidar[j], odom, laser)
    return grid, truth, np.array(poses)[:, :2] - centre, len(pairs)


def save_plot(path, grid, echo, occupied, free, track, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, no picture (pip install matplotlib)")
        return
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    kinds = [("not seen by the LiDAR", "#e1e0d9"), ("free", "#fcfcfb"), ("true positive: both occupied", "#2a78d6"),
             ("false positive: only echo", "#eb6834"), ("missed (FN): only LiDAR", "#4a3aa7"),
             ("echo occupied, no LiDAR truth", "#b5b3aa")]
    image = np.zeros(echo.shape, int)
    image[free] = 1
    image[echo & occupied], image[echo & free], image[occupied & ~echo] = 2, 3, 4
    image[echo & ~occupied & ~free] = 5
    rows, cols = np.nonzero(image)
    half = grid.n * grid.res / 2
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#fcfcfb")
    ax.imshow(image, origin="lower", extent=[-half, half, -half, half], cmap=ListedColormap([c for _, c in kinds]),
              vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax.plot(track[:, 0], track[:, 1], color="#0b0b0b", lw=1)
    ax.set(xlim=(cols.min() * grid.res - half - 0.5, cols.max() * grid.res - half + 0.5),
           ylim=(rows.min() * grid.res - half - 0.5, rows.max() * grid.res - half + 0.5), xlabel="x (m)", ylabel="y (m)")
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    handles = [Line2D([], [], ls="", marker="s", ms=9, color=c, mec="#898781", mew=0.5, label=n) for n, c in kinds]
    handles.append(Line2D([], [], color="#0b0b0b", lw=1, label="robot path"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Echo occupancy grid against a LiDAR grid: true and false positives.")
    parser.add_argument("bag")
    parser.add_argument("--model-dir", default=os.path.join(REPO, "models", "echo_unet"))
    parser.add_argument("--cell", type=float, default=0.10, help="cell size, m")
    parser.add_argument("--threshold", type=float, default=50, help="echo cell is occupied above this probability, %%")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"),
                        help="folder for <bag>_occupancy.png and .json")
    args = parser.parse_args()
    name = os.path.basename(os.path.normpath(args.bag))
    print(f"Replaying {name} ...", flush=True)
    grid, truth, track, n = build_maps(*read_bag(args.bag, args.model_dir, args.threads), args.cell)
    report(args, name, grid, truth, track, n)


def report(args, name, grid, truth, track, n):
    occupied, free = truth.truth()
    probability = 100 / (1 + np.exp(-grid.logodds.astype(np.float64)))
    print(f"\n{name}: {n} echo scans, {100 * args.cell:.0f} cm cells. "
          f"LiDAR truth: {occupied.sum()} occupied, {free.sum()} free cells")
    results = []
    for tolerance in (0, 1):
        print("\nSame cell" if tolerance == 0 else f"\nOne cell ({100 * args.cell:.0f} cm) off still counts as right")
        print(f"{'echo occupied above':<20}{'TP':>7}{'FP':>7}{'FN':>7}{'TN':>8}{'TP rate':>10}{'FP rate':>10}{'precision':>11}{'no truth':>10}")
        for threshold in sorted({*THRESHOLDS, args.threshold}):
            s = score(grid.seen & (probability > threshold), occupied, free, tolerance)
            results.append({"threshold_pct": threshold, "tolerance_cells": tolerance, **s})
            print(f"{f'{threshold:g} %':<20}{s['TP']:>7}{s['FP']:>7}{s['FN']:>7}{s['TN']:>8}{s['true_positive_rate_pct']:>9.1f}%"
                  f"{s['false_positive_rate_pct']:>9.1f}%{s['precision_pct']:>10.1f}%{s['echo_occupied_without_truth']:>10}")
    #By distance, at the chosen threshold
    echo, distance = grid.seen & (probability > args.threshold), truth.distance()
    reach = math.ceil(config.RANGE_MAX_M)
    rings = [(0, hi) for hi in range(1, reach + 1)] + [(lo, lo + 1) for lo in range(1, reach)]
    by_distance = []
    for tolerance in (0, 1):
        print(f"\nBy distance, occupied above {args.threshold:g} %, " + ("same cell" if tolerance == 0 else "one cell off still counts as right"))
        print(f"{'distance':<20}{'TP':>7}{'FP':>7}{'FN':>7}{'TN':>8}{'TP rate':>10}{'FP rate':>10}{'precision':>11}")
        for lo, hi in rings:
            s = score(echo, occupied, free, tolerance, (distance > lo) & (distance <= hi))
            by_distance.append({"from_m": lo, "to_m": hi, "threshold_pct": args.threshold, "tolerance_cells": tolerance, **s})
            print(f"{f'within {hi} m' if lo == 0 else f'only {lo}-{hi} m':<20}{s['TP']:>7}{s['FP']:>7}{s['FN']:>7}{s['TN']:>8}"
                  f"{s['true_positive_rate_pct']:>9.1f}%{s['false_positive_rate_pct']:>9.1f}%{s['precision_pct']:>10.1f}%")
    print("Distance = the closest the LiDAR was to the cell when it saw it.")

    print("\nTP rate = share of LiDAR-occupied cells the echo map found. FP rate = share of LiDAR-free cells it wrongly filled.")
    print("Precision = share of its scored occupied cells that are right. No truth = its occupied cells the LiDAR never saw, not scored.")
    print("With one cell off allowed, TP counts LiDAR cells that were found and precision counts echo cells, so precision is not TP / (TP + FP).")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}_occupancy.json")
    with open(path, "w") as f:
        json.dump({"bag": name, "cell_m": args.cell, "echo_scans": n, "lidar_occupied": int(occupied.sum()),
                   "lidar_free": int(free.sum()), "results": results, "by_distance": by_distance}, f, indent=2)
    print(f"Saved {path}")
    save_plot(os.path.join(args.out, f"{name}_occupancy.png"), grid, grid.seen & (probability > args.threshold), occupied, free,
              track, f"{name}: echo map against LiDAR, {100 * args.cell:.0f} cm cells, occupied above {args.threshold:g} %")


if __name__ == "__main__":
    main()
