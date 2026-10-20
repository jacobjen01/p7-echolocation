"""The YAML export for the C++ detector must reproduce the Python numbers exactly."""

from pathlib import Path

import numpy as np
from p7_ping_detector.config import load_config
from p7_ping_detector.export import export_template_yaml, load_template_yaml
from p7_ping_detector.preprocess import design_filter, Prefilter
from p7_ping_detector.template import Template
from scipy import signal

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'ping_detector.yaml'


def test_export_roundtrip_is_exact(tmp_path):
    cfg = load_config(CONFIG)
    tpl = Template.load(cfg.template_path())
    data = load_template_yaml(export_template_yaml(tpl, tmp_path / 't.yaml'))
    assert np.array_equal(np.array(data['samples']), tpl.samples)
    assert np.array_equal(np.array(data['analytic_imag']), tpl.analytic().imag)
    assert data['onset_index'] == tpl.onset_index
    assert data['filter_delay_samples'] == tpl.filter_delay_samples
    # running the exported SOS with zi * first sample == the Python prefilter
    x = np.random.default_rng(0).standard_normal(20000) * 0.01 + 0.003
    expected = Prefilter(design_filter(cfg.filter, cfg.sample_rate)).process(x)
    sos, zi = np.array(data['sos']), np.array(data['zi'])
    y, _ = signal.sosfilt(sos, x, zi=zi * x[0])
    assert np.array_equal(y, expected)


def test_shipped_yaml_matches_shipped_template(tmp_path):
    cfg = load_config(CONFIG)
    shipped = load_template_yaml(cfg.template_path().with_suffix('.yaml'))
    fresh = load_template_yaml(export_template_yaml(Template.load(cfg.template_path()),
                                                    tmp_path / 'fresh.yaml'))
    assert shipped == fresh, 'templates/*.yaml is stale: run "ping_detect export-template"'
