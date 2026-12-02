#Labels only: incidence angle of the labelled wall per ping and direction, INCIDENCE_DIR/<session>.npy float16 [N, 64], deg.
#A line fitted through the LiDAR points within 10 cm of the target gives the wall direction; 0 = hit square-on.
#Walls are mirrors at 7 mm waves, so a wall hit at a slant sends the chirp away (BRAINDUMP 2026-12-02).
#Corners, clutter (points not on a line) and too few points are stored as 0: they echo, or we cannot tell.
#Used with ECHO_SLANT_WEIGHT (config.SLANT_WEIGHT). Run once after step 1: python make_incidence.py
import glob
import multiprocessing
import os

import h5py
import numpy as np

import config

LOWER_DEG = config.DIRECTION_MIN_DEG - config.DIRECTION_STEP_DEG / 2
NEIGHBOUR_M = 0.10  #points this close to the target take part in the line fit
LINEARITY_MAX = 0.15  #sqrt(small / large spread) above this = not a line (corner or clutter)


def incidence(ranges, angles):
    #one ping's LiDAR beams -> incidence deg [64]
    out = np.zeros(config.N_DIRECTIONS, np.float32)
    n = int(np.isfinite(angles).sum())  #padding (NaN angle) sits at the end
    r, a = ranges[:n], angles[:n]
    x, y = r * np.cos(a), r * np.sin(a)
    direction = np.floor((np.degrees(a) - LOWER_DEG) % 360 / config.DIRECTION_STEP_DEG)
    for d in range(config.N_DIRECTIONS):
        idx = np.flatnonzero((direction == d) & np.isfinite(r))
        if not len(idx):
            continue
        b = idx[np.argmin(r[idx])]  #the beam make_targets labels with
        k = int(np.clip(NEIGHBOUR_M / (r[b] * 2 * np.pi / n), 4, 120))  #beams that span ~10 cm at this range
        q = np.stack([x, y], 1)[np.arange(b - k, b + k + 1) % n]
        q = q[np.isfinite(q).all(1)]
        q = q[np.hypot(*(q - [x[b], y[b]]).T) < NEIGHBOUR_M]
        if len(q) < 5:
            continue
        c = q - q.mean(0)
        w, v = np.linalg.eigh(c.T @ c)  #v[:, 0] = wall normal
        if np.sqrt(w[0] / max(w[1], 1e-12)) > LINEARITY_MAX:
            continue
        out[d] = np.degrees(np.arccos(min(1.0, abs(v[:, 0] @ [np.cos(a[b]), np.sin(a[b])]))))
    return out


def process(path):
    with h5py.File(path, "r") as f:
        ranges, angles = f["lidar_ranges"][:], f["lidar_angles"][:]
    result = np.stack([incidence(r, a) for r, a in zip(ranges, angles)]).astype(np.float16)
    out = os.path.join(config.INCIDENCE_DIR, os.path.basename(path).replace(".h5", ".npy"))
    np.save(out, result)
    return f"{out}: {len(result)} pings, {100 * np.mean(result > config.SLANT_DEG):.0f}% of directions slanted"


if __name__ == "__main__":
    os.makedirs(config.INCIDENCE_DIR, exist_ok=True)
    sessions = sorted(glob.glob(os.path.join(config.SESSION_DIR, "*.h5")))
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for message in pool.imap_unordered(process, sessions):
            print(message, flush=True)
