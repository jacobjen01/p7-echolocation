#Checks of target building, loss and post-processing. Run from machine_learning/: python -m pytest tests
import numpy as np
import torch

import config
from echo_ml import data, model, postprocess


def test_make_targets():
    returns = [  #(angle deg, range m) of LiDAR returns in one ping
        (0.2, 2.0),  #direction 0 deg, further away
        (-0.3, 1.0),  #direction 0 deg, nearest: wins
        (5.0, 0.10),  #closer than RANGE_MIN_M: masked
        (20.0, np.nan),  #no return: nothing
        (31.0, 1.0),  #outside the 30 deg sector: masked
        (-40.0, 1.0),  #outside the image: ignored
    ]
    angles = np.radians([[a for a, _ in returns]])
    ranges = np.array([[r for _, r in returns]])
    target_bin, mask = data.make_targets(ranges, angles)

    direction = {deg: int(deg - config.DIRECTION_MIN_DEG) for deg in (0, 5, 20, 31)}
    assert target_bin.shape == mask.shape == (1, config.N_DIRECTIONS)
    assert target_bin[0, direction[0]] == int((1.0 - config.RANGE_MIN_M) / config.RANGE_BIN_M)
    assert target_bin[0, direction[20]] == config.NOTHING_CLASS
    assert mask[0, direction[0]] and mask[0, direction[20]]
    assert not mask[0, direction[5]] and not mask[0, direction[31]]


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
    logits = torch.zeros(1, 3, config.N_RANGE_BINS + 1)  #3 directions
    logits[0, 0, 100] = 30.0  #sharp peak at bin 100: valid
    logits[0, 1, config.NOTHING_CLASS] = 30.0  #nothing wins: not valid
    #direction 2 stays flat: sigma too large, not valid
    range_m, sigma_m, valid = postprocess.logits_to_scan(
        logits, config.RANGE_MIN_M, config.RANGE_MAX_M, config.SIGMA_REJECT_M)

    assert torch.isclose(range_m[0, 0], torch.tensor(data.RANGES_M[100], dtype=torch.float32))
    assert sigma_m[0, 0] < 0.01
    assert torch.isinf(range_m[0, 1])
    assert sigma_m[0, 2] > config.SIGMA_REJECT_M
    assert valid.tolist() == [[True, False, False]]
