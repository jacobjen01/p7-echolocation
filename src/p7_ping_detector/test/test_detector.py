"""Unit tests with synthetic signals: pings at known fractional positions."""

import csv
from pathlib import Path

import numpy as np
from p7_ping_detector.build import build_template
from p7_ping_detector.cli import main as cli_main
from p7_ping_detector.config import Config, ConfigError, load_config
from p7_ping_detector.detect import detect_array
from p7_ping_detector.preprocess import design_filter, response_db
from p7_ping_detector.template import fractional_shift, Template
import pytest
from scipy.io import wavfile
from synth import FS, recording

PERIOD = FS * 1.0
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def cfg():
    return Config().validate()


@pytest.fixture(scope='module')
def template(cfg, tmp_path_factory):
    path = tmp_path_factory.mktemp('tpl') / 'train.wav'
    x = recording([0.2 * FS + i * PERIOD + 0.37 * i for i in range(6)], 6.3, seed=1)
    wavfile.write(path, FS, x.astype(np.float32))
    return build_template([path], cfg, log=lambda *a: None)


def _positions(n, start=0.3, fracs=(0.0, 0.25, 0.5, 0.73, 0.9, 0.11)):
    return [start * FS + i * PERIOD + 1000 * i + fracs[i % len(fracs)] for i in range(n)]


def test_subsample_positions(cfg, template):
    pos = _positions(5)
    dets, _ = detect_array(recording(pos, 5.2, seed=2), cfg, template)
    assert len(dets) == len(pos)
    err = np.array([d.sample_pos for d in dets]) - np.array(pos)
    # The onset is defined on the *filtered* template (-20 dB point of its
    # envelope). The synthetic ping starts at 90 kHz, above the bandpass, so
    # the filtered onset comes ~0.17 ms after the synthetic t=0. The offset
    # must be the same for every ping, to a small fraction of a sample.
    assert np.std(err) < 0.05
    assert 0 < np.mean(err) < 0.5e-3 * FS
    assert all(d.quality == 'ok' for d in dets)
    assert all(d.match > 0.95 for d in dets)


def test_strong_in_band_tone(cfg, template):
    pos = _positions(4)
    x = recording(pos, 4.2, tone=(44500.0, 0.02), seed=3)
    dets, _ = detect_array(x, cfg, template)
    err = np.array([d.sample_pos for d in dets]) - np.array(pos)
    assert len(dets) == 4
    assert np.std(err) < 0.1


def test_noise_only_gives_nothing(cfg, template):
    dets, _ = detect_array(recording([], 3.0, seed=4), cfg, template)
    assert dets == []


def test_clipped_ping_is_flagged(cfg, template):
    pos = _positions(3)
    x = np.clip(recording(pos, 3.2, amplitude=[0.05, 3.0, 0.05], seed=5), -1, 32767 / 32768)
    dets, _ = detect_array(x, cfg, template)
    assert [d.clipped for d in dets] == [False, True, False]
    assert 'clipped' in dets[1].flags


def test_interval_flags(cfg, template):
    pos = [0.3 * FS, 1.3 * FS, 2.31 * FS, 3.3 * FS, 5.3 * FS]   # 10 ms late, then a gap
    dets, _ = detect_array(recording(pos, 5.6, seed=6), cfg, template)
    assert len(dets) == 5
    assert dets[1].quality == 'ok'
    assert 'interval_long' in dets[2].flags
    assert 'interval_short' in dets[3].flags
    assert 'missed_before' in dets[4].flags and dets[4].missed_before == 1
    assert dets[2].interval_samples == pytest.approx(1.01 * FS, abs=0.1)


def test_loud_burst_does_not_hide_ping(cfg, template):
    pos = _positions(3)
    x = recording(pos, 3.2, seed=7)
    rng = np.random.default_rng(0)
    b = int(pos[1] - 0.075 * FS)                     # broadband burst 75 ms before
    x[b:b + 800] += 0.3 * rng.standard_normal(800)
    dets, det = detect_array(x, cfg, template, trace=True)
    assert len(dets) == 3
    assert abs(dets[1].sample_pos - dets[0].sample_pos - (pos[1] - pos[0])) < 0.1
    assert len(det.trace.rejected) >= 1


@pytest.mark.parametrize('block', [4096, 100003, 10 ** 7])
def test_block_size_does_not_matter(cfg, template, block):
    pos = _positions(4)
    x = recording(pos, 4.2, seed=8)
    ref, _ = detect_array(x, cfg, template, block_samples=len(x))
    got, _ = detect_array(x, cfg, template, block_samples=block)
    assert [d.sample_index for d in got] == [d.sample_index for d in ref]
    assert np.allclose([d.sample_pos for d in got], [d.sample_pos for d in ref], atol=1e-6)
    assert np.allclose([d.pslr_db for d in got], [d.pslr_db for d in ref], atol=1e-9)
    assert [d.flags for d in got] == [d.flags for d in ref]


@pytest.mark.parametrize('block', [7680, 100003])
def test_clipping_check_does_not_depend_on_block_size(cfg, template, block):
    pos = _positions(4)
    x = np.clip(recording(pos, 4.2, amplitude=[3.0, 0.05, 3.0, 3.0], seed=12), -1, 32767 / 32768)
    ref, _ = detect_array(x, cfg, template, block_samples=len(x))
    got, _ = detect_array(x, cfg, template, block_samples=block)
    assert [d.clipped for d in ref] == [True, False, True, True]
    assert [d.clipped_samples for d in got] == [d.clipped_samples for d in ref]


def test_ping_cut_at_file_start_is_flagged(cfg, template):
    pos = [-0.001 * FS, 1.0 * FS, 2.0 * FS]
    dets, _ = detect_array(recording(pos, 2.2, seed=9), cfg, template)
    assert dets and all('near_edge' not in d.flags for d in dets if d.sample_pos > 0.5 * FS)
    early = [d for d in dets if d.sample_pos < 0.5 * FS]
    assert all('near_edge' in d.flags for d in early)


def test_notch_and_passband(cfg):
    sos = design_filter(cfg.filter, FS)
    notch, mid1, mid2, low = response_db(sos, [44500, 30000, 52000, 5000], FS)
    assert notch < -30
    assert -1 < mid1 < 0.5 and -1 < mid2 < 0.5
    assert low < -40


def test_fractional_shift_matches_analytic():
    t = np.arange(4000)
    f = 0.11
    x = np.sin(2 * np.pi * f * t) * np.hanning(4000)
    y = fractional_shift(x, 0.3)
    exact = np.sin(2 * np.pi * f * (t - 0.3)) * np.hanning(4000)
    assert np.max(np.abs(y - exact)[500:3500]) < 1e-3


def test_template_roundtrip(template, tmp_path):
    template.save(tmp_path / 't.npz')
    t2 = Template.load(tmp_path / 't.npz')
    assert np.array_equal(t2.samples, template.samples)
    assert t2.onset_index == template.onset_index
    assert t2.meta == template.meta


def test_template_filter_mismatch_is_refused(cfg, template):
    other = load_config(None)
    other.filter.notch_hz = []
    with pytest.raises(ValueError, match='different filter'):
        detect_array(np.zeros(1000), other, template)


def test_config_validation(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('detection:\n  treshold_db: 20\n')
    with pytest.raises(ConfigError, match='unknown key'):
        load_config(bad)
    bad.write_text('filter:\n  bandpass_hz: [20000, 250000]\n')
    with pytest.raises(ConfigError, match='bandpass'):
        load_config(bad)


def test_shipped_config_and_template_load():
    cfg = load_config(Path(__file__).resolve().parents[1] / 'config' / 'ping_detector.yaml')
    tpl = Template.load(cfg.template_path())
    assert tpl.sample_rate == cfg.sample_rate


def test_cli_run_writes_csv(template, tmp_path):
    pos = _positions(3)
    wav = tmp_path / 'synthetic.wav'
    wavfile.write(wav, FS, (recording(pos, 3.2, seed=10) * 32767).astype(np.int16))
    template.save(tmp_path / 't.npz')
    out = tmp_path / 'out'
    assert cli_main(['run', str(wav), '--out', str(out), '--template',
                     str(tmp_path / 't.npz')]) == 0
    rows = list(csv.DictReader(open(out / 'detections.csv')))
    assert len(rows) == 3
    assert rows[0]['quality'] == 'ok' and rows[0]['clipped'] == 'no'
    assert (out / 'file_summary.csv').exists() and (out / 'dataset_summary.json').exists()


QUIET = REPO / 'recordings' / 'quiet_1s.wav'
OFF = REPO / 'recordings' / 'quiet_off.wav'


@pytest.mark.skipif(not QUIET.exists() or not OFF.exists(), reason='dataset not present')
def test_real_recordings():
    from p7_ping_detector.cli import process_file
    cfg = load_config(Path(__file__).resolve().parents[1] / 'config' / 'ping_detector.yaml')
    tpl = Template.load(cfg.template_path())
    res = process_file(QUIET, cfg, tpl)
    assert len(res.detections) == 60
    assert all(not d.flags for d in res.detections)
    iv = np.array([d.interval_samples for d in res.detections[1:]])
    assert np.all(np.abs(iv - PERIOD) < 0.002 * FS)
    assert process_file(OFF, cfg, tpl).detections == []


def test_plots_render(cfg, template, tmp_path):
    from p7_ping_detector.plot import plot_file, plot_template
    pos = _positions(3)
    x = recording(pos, 3.2, seed=11)
    rng = np.random.default_rng(1)
    b = int(pos[1] - 0.075 * FS)
    x[b:b + 800] += 0.3 * rng.standard_normal(800)        # gives a rejected candidate
    wav = tmp_path / 'synthetic.wav'
    wavfile.write(wav, FS, x.astype(np.float32))
    pngs = plot_file(wav, cfg, template, tmp_path / 'plots')
    assert [p.name for p in pngs] == ['synthetic_1_signal.png', 'synthetic_2_spectrogram.png',
                                      'synthetic_3_matched.png']
    assert all(p.stat().st_size > 10000 for p in pngs)
    assert plot_template(template, cfg, tmp_path / 't.png').exists()
