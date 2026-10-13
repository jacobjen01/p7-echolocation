"""
Configuration: YAML file -> typed dataclasses, with validation.

Every tunable number of the detector lives here, so nothing is hard-coded in
the processing code. Unknown keys in the YAML are an error (a typo should not
silently fall back to a default).
"""

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import yaml


class ConfigError(ValueError):
    """Raised when the configuration file is invalid."""


@dataclass
class FilterConfig:
    # Butterworth bandpass edges in Hz. Keeps the chirp band, removes DC,
    # audible noise and the steady 95/190 kHz tones.
    bandpass_hz: Tuple[float, float] = (20000.0, 70000.0)
    # Order of the bandpass prototype (the bandpass itself is twice this).
    bandpass_order: int = 4
    # Narrow notch filters for steady tones inside the band (Hz).
    notch_hz: List[float] = field(default_factory=lambda: [44500.0, 61450.0])
    # Notch quality factor: bandwidth = frequency / Q (30 -> about 1.5-2 kHz).
    notch_q: float = 30.0


@dataclass
class DetectionConfig:
    # A ping must rise this many dB above the noise floor of the
    # matched-filter envelope to be detected.
    threshold_db: float = 20.0
    # After the first threshold crossing, the highest envelope point within
    # this window is taken as the direct-path peak. It must be at least as
    # long as the template, because the template's own sidelobes *before*
    # the main peak already cross the threshold.
    search_ms: float = 6.0
    # After a detected ping, ignore everything for this long (echoes).
    holdoff_s: float = 0.7
    # Noise floor = median of the envelope in windows of this length.
    noise_window_s: float = 0.5
    # Nominal ping period, and how far an interval may deviate before
    # it is flagged.
    expected_period_s: float = 1.0
    period_tolerance_ms: float = 5.0
    # Candidates whose match (similarity to the template, 0..1) is lower are
    # not pings at all and are skipped.
    min_match: float = 0.2
    # Detections with a match below this get the flag 'low_match' (often:
    # wrong template for this recording, or an echo overlapping the ping).
    good_match: float = 0.5
    # Detections with a lower SNR get the flag 'low_snr'.
    min_snr_db: float = 25.0
    # Peak-to-sidelobe ratio is measured in this window after the peak (ms).
    sidelobe_window_ms: Tuple[float, float] = (0.2, 5.0)
    # Detections whose PSLR is lower get the flag 'low_pslr'.
    min_pslr_db: float = 3.0
    # Raw samples at or above this fraction of full scale count as clipped.
    clip_level: float = 0.999
    # A ping is flagged 'clipped' if at least this many samples are clipped.
    clip_min_samples: int = 2
    # The clipping check looks from this long before the onset to the end
    # of the template.
    clip_pre_ms: float = 0.5
    # Audio is processed in blocks of this length (memory use, and the same
    # structure as the live node).
    block_s: float = 4.0


@dataclass
class TemplateBuildConfig:
    # Template length and how much of it lies before the ping onset.
    length_ms: float = 5.5
    pre_ms: float = 0.5
    # Onset = first point where the averaged ping's envelope reaches this
    # level relative to its peak.
    onset_db: float = -20.0
    # Pings may be shifted by at most this much while aligning them.
    max_shift_ms: float = 0.5
    # Pings whose correlation with the average is lower are rejected.
    min_corr: float = 0.9
    # Align-and-average passes.
    iterations: int = 3


@dataclass
class PlotConfig:
    # Excerpt of the file used for the diagnostic plots.
    start_s: float = 0.0
    seconds: float = 5.0
    # Which detected ping (index within the excerpt) to zoom in on.
    ping: int = 0
    # Length of the spectrogram plot, from the start of the excerpt.
    spectrogram_s: float = 3.0


@dataclass
class Config:
    sample_rate: int = 384000
    # WAV channel to use (AudioMoth files are mono).
    channel: int = 0
    # Path of the template .npz, relative to the config file.
    template: str = '../templates/ping_template_v1.npz'
    # File name patterns skipped when a directory is processed.
    exclude: List[str] = field(default_factory=lambda: ['*_reference.wav'])
    filter: FilterConfig = field(default_factory=FilterConfig)  # noqa: A003
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    template_build: TemplateBuildConfig = field(default_factory=TemplateBuildConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    # Directory of the loaded config file (for resolving relative paths).
    base_dir: Optional[Path] = None

    def template_path(self) -> Path:
        path = Path(self.template)
        if not path.is_absolute() and self.base_dir is not None:
            path = (self.base_dir / path).resolve()
        return path

    def validate(self) -> 'Config':
        fs = self.sample_rate
        f = self.filter
        d = self.detection
        b = self.template_build
        lo, hi = f.bandpass_hz
        _check(fs > 0, 'sample_rate must be positive')
        _check(0 < lo < hi < fs / 2,
               f'filter.bandpass_hz must satisfy 0 < low < high < {fs / 2:g}')
        _check(1 <= f.bandpass_order <= 10, 'filter.bandpass_order must be 1..10')
        for f0 in f.notch_hz:
            _check(0 < f0 < fs / 2, f'notch frequency {f0} must be between 0 and {fs / 2:g}')
        _check(f.notch_q > 0, 'filter.notch_q must be positive')
        _check(d.threshold_db > 0, 'detection.threshold_db must be positive')
        _check(d.search_ms > 0, 'detection.search_ms must be positive')
        _check(0 <= d.min_match <= d.good_match <= 1,
               'detection: need 0 <= min_match <= good_match <= 1')
        _check(d.holdoff_s * 1000 > d.search_ms + d.sidelobe_window_ms[1],
               'detection.holdoff_s must be longer than search + sidelobe window')
        _check(d.noise_window_s > 0, 'detection.noise_window_s must be positive')
        _check(d.expected_period_s > 0, 'detection.expected_period_s must be positive')
        _check(0 <= d.sidelobe_window_ms[0] < d.sidelobe_window_ms[1],
               'detection.sidelobe_window_ms must be (start, end) with start < end')
        _check(0 < d.clip_level <= 1, 'detection.clip_level must be in (0, 1]')
        _check(d.clip_min_samples >= 1, 'detection.clip_min_samples must be >= 1')
        _check(d.block_s > 0, 'detection.block_s must be positive')
        _check(0 <= b.pre_ms < b.length_ms, 'template_build: need 0 <= pre_ms < length_ms')
        _check(b.onset_db < 0, 'template_build.onset_db must be negative')
        _check(0 < b.min_corr <= 1, 'template_build.min_corr must be in (0, 1]')
        _check(b.iterations >= 1, 'template_build.iterations must be >= 1')
        _check(self.plot.seconds > 0, 'plot.seconds must be positive')
        _check(self.plot.spectrogram_s > 0, 'plot.spectrogram_s must be positive')
        return self


def _check(ok: bool, message: str):
    if not ok:
        raise ConfigError(message)


def _from_dict(cls, data, where):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f'{where}: expected a mapping, got {type(data).__name__}')
    known = {f.name: f for f in fields(cls) if f.name != 'base_dir'}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f'{where}: unknown key(s) {unknown}; allowed: {sorted(known)}')
    kwargs = {}
    defaults = cls()
    for name, value in data.items():
        default = getattr(defaults, name)
        if is_dataclass(default):
            kwargs[name] = _from_dict(type(default), value, f'{where}.{name}')
        elif isinstance(default, tuple):
            if not isinstance(value, (list, tuple)) or len(value) != len(default):
                raise ConfigError(f'{where}.{name}: expected a list of {len(default)} numbers')
            kwargs[name] = tuple(float(v) for v in value)
        elif isinstance(default, list):
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f'{where}.{name}: expected a list')
            kwargs[name] = list(value)
        elif isinstance(default, bool):
            kwargs[name] = bool(value)
        elif isinstance(default, int):
            if isinstance(value, float) and not value.is_integer():
                raise ConfigError(f'{where}.{name}: expected an integer')
            kwargs[name] = int(value)
        elif isinstance(default, float):
            kwargs[name] = float(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path=None) -> Config:
    """Load and validate a YAML config. Without a path, use the defaults."""
    if path is None:
        return Config().validate()
    path = Path(path)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    cfg = _from_dict(Config, data, path.name)
    cfg.base_dir = path.resolve().parent
    return cfg.validate()


def default_config_path() -> Path:
    """Config shipped with the package (source tree or colcon install)."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / 'config' / 'ping_detector.yaml']
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory('p7_ping_detector'))
        candidates.append(share / 'config' / 'ping_detector.yaml')
    except Exception:  # not in a ROS environment, or package not installed
        pass
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise ConfigError('no default config found; pass --config')
