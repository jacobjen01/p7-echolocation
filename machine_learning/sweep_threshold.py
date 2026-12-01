#One-off: sweep the live acceptance rule (P(nothing) < p_max and sigma <= a + b * range) on rooms never trained on.
#Run from machine_learning/: python sweep_threshold.py runs/<run>
import sys

import numpy as np
import torch

import config
from echo_ml import data, model

LOCATIONS = ["obstacle_room", "movement", "hallway", "cluttered_room"]
run_dir, net, _ = model.load_run(sys.argv[1], model.choose_device())
loader = torch.utils.data.DataLoader(data.EchoDataset(LOCATIONS), batch_size=64, num_workers=8)
centres = config.RANGE_MIN_M + config.RANGE_BIN_M * (np.arange(config.N_RANGE_BINS) + 0.5)
P0, MEAN, SIG, ARG, TB, MASK = [], [], [], [], [], []
with torch.no_grad():
    for image, target_bin, mask in loader:
        p = torch.softmax(net(image.to(next(net.parameters()).device)).float(), dim=-1).cpu().numpy()
        q = p[..., :-1] / np.maximum(p[..., :-1].sum(-1, keepdims=True), 1e-12)
        mean = q @ centres
        P0.append(p[..., -1]); MEAN.append(mean); ARG.append(centres[p[..., :-1].argmax(-1)])
        SIG.append(np.sqrt((q * (centres - mean[..., None]) ** 2).sum(-1))); TB.append(target_bin.numpy()); MASK.append(mask.numpy())
p0, mean, sig, rng, tb, mask = (np.concatenate(x) for x in (P0, MEAN, SIG, ARG, TB, MASK))
obstacle = mask & (tb < config.NOTHING_CLASS)
target = np.where(obstacle, centres[np.minimum(tb, config.N_RANGE_BINS - 1)], np.nan)
right_dist = np.abs(rng - target) <= config.HIT_TOLERANCE_M + config.HIT_TOLERANCE_PER_M * target
print(f"{run_dir}: {len(tb)} pings, {obstacle.sum()} obstacle directions")
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]
print("p_max    a     b  | score  precision  recall | precision per reported range " + " ".join(f"{lo}-{hi}m" for lo, hi in BANDS))
for p_max in (0.5, 0.4, 0.3):
    for a in (0.30, 0.25, 0.20, 0.15, 0.10):
        for b in (0.05, 0.025, 0.0):
            rep = mask & (p0 < p_max) & (sig <= a + b * mean)
            hit = rep & obstacle & right_dist
            score = 100 * hit.sum() / (obstacle.sum() + rep.sum() - hit.sum())
            band = [100 * (hit & (rng >= lo) & (rng < hi)).sum() / max((rep & (rng >= lo) & (rng < hi)).sum(), 1) for lo, hi in BANDS]
            print(f"{p_max:5.1f} {a:5.2f} {b:5.3f} | {score:5.1f}  {100 * hit.sum() / max(rep.sum(), 1):8.1f}  {100 * hit.sum() / obstacle.sum():6.1f} | "
                  + "   ".join(f"{v:5.1f}" for v in band))
