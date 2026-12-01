#Figure fig/self_echo_mean_image.png: echoes that are part of the robot stay at the same direction and range in every ping, real objects move.
#Average the echo images over many pings per recording group and look for near, persistent stripes.
#Needs the processed data (ECHO_DATA_DIR): python scripts/make_fig_self_echo.py fig/self_echo_mean_image.png
import glob
import os
import sys

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "machine_learning"))
import config  #noqa: E402
from echo_ml import metrics  #noqa: E402

R = metrics.RANGES_M
DIRS = config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS)
GROUPS = {"Spot walking (data_30_11_2026)": "continuous_*", "Spot walking (clean room, 11-19)": "moving_clean*",
          "Standing, building A1": "standing_still_[1-4]_*"}
near = R < 2.0
fig, axes = plt.subplots(1, len(GROUPS), figsize=(15, 4.5), sharey=True)
for ax, (name, pattern) in zip(axes, GROUPS.items()):
    files = [p for p in glob.glob(os.path.join(config.PROCESSED_DIR, pattern + ".h5")) if "_aug" not in p]
    total, square, n, strong = 0, 0, 0, 0
    for p in files:
        with h5py.File(p, "r") as f:
            im = f["image"][:].astype(np.float32)
        total, square, n = total + im.sum(0), square + (im ** 2).sum(0), n + len(im)
        strong = strong + (im > 1.0).sum(0)  #8.7 dB above the image median
    mean = total / n
    std = np.sqrt(square / n - mean ** 2)
    print(f"== {name}: {len(files)} recordings, {n} pings")
    excess = mean - np.median(mean, axis=0, keepdims=True)  #over the other directions at the same range: range trend removed
    m = np.where(near[None], excess, -np.inf)
    for i in np.argsort(m.ravel())[::-1][:10]:  #10 strongest near excesses
        k, b = divmod(int(i), mean.shape[1])
        print(f"   {DIRS[k]:+7.1f} deg, {R[b]:.2f} m: {20 * excess[k, b] / np.log(10):4.1f} dB above the other directions, "
              f"strong (>8.7 dB over median) in {100 * strong[k, b] / n:3.0f}% of pings")
    shown = ax.imshow(20 * excess[:, near] / np.log(10), aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=8,
                      extent=[R[near][0], R[near][-1], DIRS[0], DIRS[-1]])
    ax.set_title(f"{name}\n{n} pings")
    ax.set_xlabel("range (m)")
axes[0].set_ylabel("direction (deg, 0 = forward)")
fig.colorbar(shown, ax=axes, label="mean echo over the other directions at that range (dB)")
fig.savefig(sys.argv[1], dpi=150, bbox_inches="tight")
print("saved", sys.argv[1])
