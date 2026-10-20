"""Tests for the ring buffer used by multi_recorder and replay_recorder."""

import numpy as np
from p7_recorder.audio_buffer import AudioBuffer

FS = 1000                       # small numbers keep the tests readable


def filled(n_blocks, block=100, capacity=500, lost_at=()):
    buf = AudioBuffer(capacity, FS)
    for b in range(n_blocks):
        first = b * block
        buf.write(np.arange(first, first + block) % 30000, stamp_ns=first * 1_000_000,
                  discontinuity=b in lost_at)
    return buf


def test_continuous_reads_have_no_gaps_or_duplicates():
    buf = filled(4)
    cursor, got = 0, []
    c = buf.read(0, 150)                      # no cursor: newest 150 samples
    assert c.first_sample_index == 250 and len(c.data) == 150
    cursor = c.first_sample_index + len(c.data)
    for b in range(4, 9):
        buf.write(np.arange(b * 100, b * 100 + 100), stamp_ns=b * 100 * 1_000_000)
        c = buf.read(cursor, 1000)
        assert not c.gap and c.first_sample_index == cursor
        got.append(c.data)
        cursor += len(c.data)
    assert np.array_equal(np.concatenate(got), np.arange(400, 900))


def test_fresh_stream_starts_at_zero():
    buf = AudioBuffer(500, FS)
    c = buf.read(0, 300)
    assert c.first_sample_index == 0 and len(c.data) == 0
    buf.write(np.arange(100), stamp_ns=0)
    c = buf.read(0, 300)                      # cursor still 0: everything from 0
    assert c.first_sample_index == 0 and np.array_equal(c.data, np.arange(100))


def test_wraparound_returns_the_right_samples():
    buf = filled(12)                          # 1200 written into 500 slots
    c = buf.read(800, 1000)
    assert np.array_equal(c.data, np.arange(800, 1200))


def test_overwritten_cursor_gives_gap_and_newest_data():
    buf = filled(12)
    c = buf.read(100, 200)
    assert c.gap and c.first_sample_index == 1000 and len(c.data) == 200


def test_cursor_in_the_future_means_restart():
    buf = filled(3)
    c = buf.read(5000, 100)
    assert c.gap and c.first_sample_index == 200


def test_chunk_stops_before_driver_overflow():
    buf = filled(5, lost_at=(3,))             # samples lost just before index 300
    c = buf.read(100, 1000)
    assert not c.gap and c.first_sample_index == 100 and len(c.data) == 200
    c = buf.read(300, 1000)
    assert c.gap and c.first_sample_index == 300 and len(c.data) == 200


def test_stamp_is_interpolated_inside_a_block():
    buf = filled(3)
    assert buf.read(150, 10).stamp_ns == 150 * 1_000_000


def test_max_samples_cap():
    buf = filled(5)
    c = buf.read(100, 30)
    assert c.first_sample_index == 100 and len(c.data) == 30 and c.newest_sample_index == 500


def test_window_is_clipped_to_buffer():
    buf = filled(12)
    c = buf.window(600, 1300)
    assert c.first_sample_index == 700 and np.array_equal(c.data, np.arange(700, 1200))
