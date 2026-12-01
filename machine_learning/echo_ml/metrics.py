#Scan metrics and a threshold baseline (steps 3, 4). Only masked-in directions count.
#Baseline: first range bin above a threshold. If the network cannot beat it, it learned nothing useful.
import numpy as np

import config
from echo_ml.data import RANGES_M


def _percent(count, total):
    return float(100.0 * count / total) if total else float("nan")  #NaN when there is nothing to score


def scan_metrics(range_m, valid, target_bin, mask):
    #Inputs [N, 64]: predicted range (m), valid, target bin, mask. Returns a dict:
    #score_pct (step 3 picks the best epoch on it), hit_<band>_pct (obstacles hit per LiDAR range band),
    #found_obstacle_pct (obstacle directions with any reported range: range error alone favours a net that rarely reports),
    #range_error_cm (mean abs error where both give a range), within_5cm_pct, within_10cm_pct,
    #missed_obstacle_pct (obstacle < NEAR_OBSTACLE_M not seen or > MISS_TOO_FAR_M too far),
    #false_alarm_pct (obstacle reported where there is nothing)
    has_obstacle = mask & (target_bin != config.NOTHING_CLASS)
    target_m = np.append(RANGES_M, np.inf)[target_bin]  #(N, 64), inf = nothing

    both = has_obstacle & valid
    error_m = np.abs(range_m[both] - target_m[both])

    near = has_obstacle & (target_m < config.NEAR_OBSTACLE_M)
    with np.errstate(invalid="ignore"):  #inf - inf outside `near`
        missed = near & (~valid | (range_m - target_m > config.MISS_TOO_FAR_M))

    target_nothing = mask & (target_bin == config.NOTHING_CLASS)
    #hit = reported within HIT_TOLERANCE (grows with range). score = hits / (obstacles + reports - hits):
    #100 only if every obstacle is hit and nothing else is reported, so neither caution nor guessing wins.
    with np.errstate(invalid="ignore"):
        hit = both & (np.abs(range_m - target_m) <= config.HIT_TOLERANCE_M + config.HIT_TOLERANCE_PER_M * target_m)
    reported = mask & valid
    bands = {f"hit_{lo}-{lo + 1}m_pct": _percent((hit & (target_m >= lo) & (target_m < lo + 1)).sum(),
                                                 (has_obstacle & (target_m >= lo) & (target_m < lo + 1)).sum()) for lo in range(5)}
    return {
        "score_pct": _percent(hit.sum(), has_obstacle.sum() + reported.sum() - hit.sum()),
        **bands,
        "found_obstacle_pct": _percent(both.sum(), has_obstacle.sum()),
        "range_error_cm": float(100.0 * error_m.mean()) if error_m.size else float("nan"),
        "within_5cm_pct": _percent((error_m <= 0.05).sum(), error_m.size),
        "within_10cm_pct": _percent((error_m <= 0.10).sum(), error_m.size),
        "missed_obstacle_pct": _percent(missed.sum(), near.sum()),
        "false_alarm_pct": _percent((target_nothing & valid).sum(), target_nothing.sum()),
    }


def baseline_scan(images, threshold):
    #images [N, 64, 512] -> range_m [N, 64] (inf if no bin above threshold), valid [N, 64]
    above = images > threshold
    first = above.argmax(axis=-1)  #argmax returns the first True
    found = above.any(axis=-1)
    return np.where(found, RANGES_M[first], np.inf), found


def cfar_image(images, guard=5, train=40):
    #CA-CFAR along range: each pixel's strength over the mean of `train` bins each side, `guard` bins next to it left out.
    #A threshold on this image (baseline_scan) is a CFAR detector. 5 bins = 5 cm, 40 bins = 38 cm. -> log ratio, float16
    n = images.shape[-1]
    i = np.arange(n)
    a, b, c, d = (np.clip(i + k, 0, n) for k in (-guard - train, -guard, guard + 1, guard + 1 + train))
    out = np.empty(images.shape, np.float16)
    for s in range(0, len(images), 1000):  #chunks keep the float32 copies small
        amp = np.exp(images[s:s + 1000].astype(np.float32))
        cum = np.concatenate([np.zeros(amp.shape[:-1] + (1,), np.float32), np.cumsum(amp, axis=-1)], axis=-1)
        mean = (cum[..., b] - cum[..., a] + cum[..., d] - cum[..., c]) / (b - a + d - c)
        out[s:s + 1000] = np.log(amp / np.maximum(mean, 1e-12))
    return out


def choose_baseline_threshold(images, target_bin, mask):
    #Best threshold on the given (validation) data. Score: share of masked directions that are
    #right, i.e. within 10 cm of an obstacle or "nothing" where there is nothing.
    target_m = np.append(RANGES_M, np.inf)[target_bin]
    target_nothing = target_bin == config.NOTHING_CLASS
    sample = images[::10].astype(np.float32)  #every 10th ping is enough for the value spread
    candidates = np.linspace(np.median(sample), sample.max(), 40)  #shortcut: coarse search, refine if the baseline gets close

    def score(threshold):
        range_m, valid = baseline_scan(images, threshold)
        with np.errstate(invalid="ignore"):  #inf - inf where both say nothing
            right = np.where(target_nothing, ~valid, valid & (np.abs(range_m - target_m) <= 0.10))
        return right[mask].mean()

    return float(max(candidates, key=score))
