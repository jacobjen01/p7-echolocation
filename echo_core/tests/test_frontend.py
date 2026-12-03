#Simulated echo from a known point must land in the right pixel. Run from repo root: python -m pytest echo_core/tests
import numpy as np

from echo_core import config
from echo_core.frontend import TEMPLATE, ping_to_image, speed_of_sound, sync_session


def test_sync_session():
    #Drifting mics, lasting 384-sample jumps and side peaks on 15% of pings must come out on the true sample.
    rng = np.random.default_rng(1)
    n, jump = 600, config.USB_PACKET_SAMPLES
    ping = 1800 + rng.integers(-20, 20, n) + 1040 * (rng.random(n) < 0.2)  #window start varies, step 1 sometimes 2.7 ms early
    offset, drift = rng.integers(-500, 500, config.N_MICS), rng.uniform(-0.05, 0.05, config.N_MICS)
    jumps = np.stack([np.searchsorted(np.sort(rng.integers(0, n, 2)), np.arange(n), side="right")
                      * rng.choice([-1, 1]) for _ in range(config.N_MICS)], axis=1)  #two lasting jumps per mic
    truth = np.round(ping[:, None] + offset + np.arange(n)[:, None] * drift + jump * jumps).astype(int)
    side = rng.random(truth.shape) < 0.15
    found = truth + side * rng.choice([-190, -80, -36, 36, 80, 190], truth.shape)
    assert np.mean(np.abs(sync_session(found) - truth) <= 1) > 0.99


def test_point_reflector():
    fs, c = config.SAMPLE_RATE_HZ, speed_of_sound(20.0)
    audio = np.zeros((config.N_MICS, round(fs * config.PING_WINDOW_S)))
    emitted_s = 0.002  #chirp starts 2 ms into the window
    target = 1.5 * np.array([np.cos(np.radians(10.0)), np.sin(np.radians(10.0))])  #1.5 m, 10 deg left

    def add_chirp(mic, time_s, amplitude):
        start = round(time_s * fs)
        audio[mic, start:start + len(TEMPLATE)] += amplitude * TEMPLATE

    for mic, position in enumerate(config.MIC_POSITIONS_M):
        add_chirp(mic, emitted_s + np.linalg.norm(position) / c, 1.0)  #direct chirp
        echo_path = np.linalg.norm(target) + np.linalg.norm(target - position)
        add_chirp(mic, emitted_s + echo_path / c, 0.05)  #echo, much weaker
    audio += np.random.default_rng(0).normal(0, 0.002, audio.shape)  #noise

    image = ping_to_image((audio * 20000).astype(np.int16), 20.0)

    assert image.shape == (config.N_DIRECTIONS, config.N_RANGE_BINS)
    direction, range_bin = np.unravel_index(image.argmax(), image.shape)
    bin_m = (config.RANGE_MAX_M - config.RANGE_MIN_M) / config.N_RANGE_BINS
    assert abs(config.DIRECTION_MIN_DEG + direction * config.DIRECTION_STEP_DEG - 10.0) <= config.DIRECTION_STEP_DEG / 2
    assert abs(config.RANGE_MIN_M + (range_bin + 0.5) * bin_m - 1.5) <= 0.02


def test_motion_compensate():
    #Robot 0.3 m further along x and turned 11.25 deg (2 rows) since the old ping: the old echo must move onto the new one
    from echo_core.frontend import RANGES_M, motion_compensate
    yaw = np.radians(2 * config.DIRECTION_STEP_DEG)
    ahead = round(-config.DIRECTION_MIN_DEG / config.DIRECTION_STEP_DEG)  #row of 0 deg
    images = np.zeros((2, config.N_DIRECTIONS, config.N_RANGE_BINS), np.float32)
    wall = np.argmin(np.abs(RANGES_M - 2.0))
    images[0, ahead, wall] = 1  #newest: wall 2 m straight ahead
    images[1, ahead + 2, np.argmin(np.abs(RANGES_M - 2.3))] = 1  #old: 0.3 m further, 2 rows to the left (robot turned left since)
    poses = np.array([[1.0, 0.0, yaw], [1.0 - 0.3 * np.cos(yaw), -0.3 * np.sin(yaw), 0.0]])
    out = motion_compensate(images, poses)
    assert out[1, ahead, wall - 1:wall + 2].max() == 1  #within 1 bin: both ranges are rounded to bins
    assert motion_compensate(images, np.full((2, 3), np.nan)) is images
