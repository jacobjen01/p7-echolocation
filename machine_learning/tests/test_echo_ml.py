#Checks of chirp detection, target building, loss and post-processing. Run from machine_learning/: python -m pytest tests
import importlib

import numpy as np
import torch
from echo_core.frontend import TEMPLATE

import config
from echo_ml import data, model, postprocess


def test_find_chirps():
    #10 Hz chirps with a loud far-wall echo 20 ms before one chirp and one chirp missing (dropped audio)
    fs = config.SAMPLE_RATE_HZ
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 30, (config.N_MICS, 3 * fs))
    chirps = [round(0.05 * fs + k * 0.1 * fs) + 7 * k for k in range(29) if k != 9]  #7 samples of timer drift per chirp
    for c in chirps:
        audio[:, c:c + len(TEMPLATE)] += 3000 * TEMPLATE / np.abs(TEMPLATE).max()
    echo = chirps[5] - round(0.02 * fs)
    audio[:, echo:echo + len(TEMPLATE)] += 2000 * TEMPLATE / np.abs(TEMPLATE).max()
    found = importlib.import_module("1_convert_bags").find_chirps(audio.astype(np.int16))
    assert len(found) == len(chirps)
    assert np.all(np.abs(found - chirps) < round(0.002 * fs))  #within 2 ms, before PRE_CHIRP_S runs out


def test_make_targets():
    returns = [  #(angle deg, range m) of LiDAR returns in one ping
        (0.2, 2.0),  #direction 0 deg, further away
        (-0.3, 1.0),  #direction 0 deg, nearest: wins
        (5.6, 0.30),  #closer than BLOCKED_M: masked
        (22.5, np.nan),  #only beam without return: LiDAR blind, masked
        (45.0, np.nan), (45.5, 3.0), (46.0, 3.5),  #one of three without return: nearest return counts
        (67.5, 7.0),  #return beyond RANGE_MAX_M: nothing, scored
        (178.0, 2.0),  #wraps round to the -180 deg bin
        (np.nan, np.nan),  #padding: no beam at all
    ]
    angles = np.radians([[a for a, _ in returns]])
    ranges = np.array([[r for _, r in returns]])
    target_bin, mask = data.make_targets(ranges, angles)

    direction = {deg: round((deg - config.DIRECTION_MIN_DEG) / config.DIRECTION_STEP_DEG) for deg in (-180, 0, 5.6, 22.5, 45, 67.5)}
    assert target_bin.shape == mask.shape == (1, config.N_DIRECTIONS)
    assert target_bin[0, direction[0]] == int((1.0 - config.RANGE_MIN_M) / config.RANGE_BIN_M)
    assert target_bin[0, direction[-180]] == int((2.0 - config.RANGE_MIN_M) / config.RANGE_BIN_M)
    assert target_bin[0, direction[45]] == int((3.0 - config.RANGE_MIN_M) / config.RANGE_BIN_M)
    assert target_bin[0, direction[67.5]] == config.NOTHING_CLASS
    assert mask[0, direction[0]] and mask[0, direction[45]] and mask[0, direction[67.5]]
    assert not mask[0, direction[5.6]] and not mask[0, direction[22.5]]


def test_loss():
    target_bin = torch.tensor([[100, config.NOTHING_CLASS]])  #1 ping, 2 directions
    mask = torch.tensor([[True, True]])
    right = torch.zeros(1, 2, config.N_RANGE_BINS + 1)
    right[0, 0, 100] = right[0, 1, config.NOTHING_CLASS] = 20.0
    wrong = torch.zeros(1, 2, config.N_RANGE_BINS + 1)
    wrong[0, 0, 300] = wrong[0, 1, 50] = 20.0
    assert model.masked_soft_cross_entropy(right, target_bin, mask) < model.masked_soft_cross_entropy(wrong, target_bin, mask)

    #All masked: 0, no NaN, gradients still finite
    wrong.requires_grad_(True)
    loss = model.masked_soft_cross_entropy(wrong, target_bin, torch.zeros_like(mask))
    loss.backward()
    assert loss.item() == 0.0 and torch.isfinite(wrong.grad).all()


def test_postprocess():
    logits = torch.zeros(1, 4, config.N_RANGE_BINS + 1)  #4 directions
    logits[0, 0, 100] = 30.0  #sharp peak at bin 100: valid
    logits[0, 1, config.NOTHING_CLASS] = 30.0  #nothing wins: not valid
    #direction 2 stays flat: sigma too large, not valid
    logits[0, 3, :config.N_RANGE_BINS] = -10.0  #obstacle spread over 21 bins: "nothing" beats every single bin
    logits[0, 3, 90:111], logits[0, 3, config.NOTHING_CLASS] = 5.0, 7.0  #but P(nothing) is only ~0.26: valid
    range_m, sigma_m, valid = postprocess.logits_to_scan(
        logits, config.RANGE_MIN_M, config.RANGE_MAX_M, config.SIGMA_REJECT_M, config.SIGMA_REJECT_PER_M)

    assert torch.isclose(range_m[0, 0], torch.tensor(data.RANGES_M[100], dtype=torch.float32))
    assert sigma_m[0, 0] < 0.01
    assert torch.isinf(range_m[0, 1])
    assert sigma_m[0, 2] > config.SIGMA_REJECT_M
    assert valid.tolist() == [[True, False, False, True]]


def test_augment_ping():
    #Same shapes, audio changed, sync moved at most AUGMENT_SYNC_SAMPLES, and over many pings some mic is dropped
    step2 = importlib.import_module("2_make_dataset")
    rng = np.random.default_rng(0)
    audio, direct = np.ones((config.N_MICS, 100), np.int16), np.full(config.N_MICS, 50)
    dropped = 0
    for _ in range(50):
        a, d, t = step2.augment_ping(audio, direct, 20.0, rng)
        assert a.shape == audio.shape and d.shape == direct.shape and not np.allclose(a, audio)
        assert np.abs(d - direct).max() <= config.AUGMENT_SYNC_SAMPLES and abs(t - 20.0) < 10
        dropped += (np.abs(a).sum(axis=1) == 0).any()
    assert 0 < dropped < 50


def test_not_glass(tmp_path):
    #Pings within GLASS_MARGIN_S of a marked second are dropped; no label file keeps every ping
    step1 = importlib.import_module("1_convert_bags")
    bag = tmp_path / "walk_1"
    t = np.arange(100.0, 110.0, 0.1)
    assert step1.not_glass(str(bag), t).all()
    (tmp_path / "walk_1.window_labels_per_second.json").write_text('{"window_snapshot_times_ns": [104000000000]}')
    keep = step1.not_glass(str(bag), t)
    assert not keep[np.abs(t - 104) <= config.GLASS_MARGIN_S - 0.01].any() and keep[np.abs(t - 104) > config.GLASS_MARGIN_S + 0.01].all()


def test_cfar_image():
    #Loud flat ringing up to 0.8 m, one weaker echo at 2 m: a plain threshold fires on the ringing, CFAR on the echo
    from echo_ml import metrics
    image = np.zeros((1, config.N_DIRECTIONS, config.N_RANGE_BINS), np.float32)
    ringing, echo = np.searchsorted(data.RANGES_M, [0.8, 2.0])
    image[..., :ringing] = 3.0
    image[..., echo] = 1.5
    plain_m, _ = metrics.baseline_scan(image, 1.0)
    cfar_m, valid = metrics.baseline_scan(metrics.cfar_image(image), 1.0)
    assert np.allclose(plain_m, data.RANGES_M[0])
    assert valid.all() and np.allclose(cfar_m, data.RANGES_M[echo])
