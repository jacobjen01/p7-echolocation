#Simulated echo from a known point must land in the right pixel. Run from repo root: python -m pytest echo_core/tests
import numpy as np

from echo_core import config
from echo_core.frontend import TEMPLATE, ping_to_image, speed_of_sound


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

<<<<<<< HEAD
    image = ping_to_image((audio * 20000).astype(np.int16), np.zeros(config.N_MICS), 20.0)
=======
    image = ping_to_image((audio * 20000).astype(np.int16), 20.0)
>>>>>>> 854fe103c699c3f48e062fe77b3dbf07ab76bab3

    assert image.shape == (config.N_DIRECTIONS, config.N_RANGE_BINS)
    direction, range_bin = np.unravel_index(image.argmax(), image.shape)
    bin_m = (config.RANGE_MAX_M - config.RANGE_MIN_M) / config.N_RANGE_BINS
    assert abs(config.DIRECTION_MIN_DEG + direction * config.DIRECTION_STEP_DEG - 10.0) <= 1.0
    assert abs(config.RANGE_MIN_M + (range_bin + 0.5) * bin_m - 1.5) <= 0.02
