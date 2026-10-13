"""
Diagnostic plots that show each processing step.

1. ``*_1_signal.png``        raw and filtered signal, plus a zoom on one ping
2. ``*_2_spectrogram.png``   spectrogram of the first ``plot.spectrogram_s`` seconds
3. ``*_3_matched.png``       matched-filter envelope (dB above noise) with detections,
                             plus a zoom showing how one ping's peak was chosen

Plots use a short excerpt of the file (``plot.start_s``, ``plot.seconds``).
"""

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402,I100
import numpy as np  # noqa: E402,I100
from scipy import signal  # noqa: E402

from .config import Config  # noqa: E402
from .detect import detect_array  # noqa: E402
from .preprocess import design_filter, response_db  # noqa: E402
from .template import Template  # noqa: E402
from .wavio import read_all, wav_info  # noqa: E402

OK_COLOR = '#1a9850'
FLAG_COLOR = '#d73027'


def _minmax(x: np.ndarray, n: int = 3000):
    """Shrink a long signal for plotting while keeping every peak visible."""
    if len(x) <= 2 * n:
        return np.arange(len(x)), x
    step = len(x) // n
    m = (len(x) // step) * step
    blocks = x[:m].reshape(-1, step)
    idx = np.repeat(np.arange(blocks.shape[0]) * step, 2)
    vals = np.column_stack([blocks.min(axis=1), blocks.max(axis=1)]).ravel()
    return idx, vals


def _maxpool(x: np.ndarray, n: int = 4000):
    """Shrink a long curve for plotting, keeping its upper edge (the peaks)."""
    if len(x) <= 2 * n:
        return np.arange(len(x)), x
    step = len(x) // n
    m = (len(x) // step) * step
    return np.arange(0, m, step), x[:m].reshape(-1, step).max(axis=1)


def _style(ax):
    ax.grid(alpha=0.25)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_file(path, cfg: Config, template: Template, out_dir) -> List[Path]:
    path, out_dir = Path(path), Path(out_dir)
    fs = cfg.sample_rate
    info = wav_info(path)
    start = int(cfg.plot.start_s * fs)
    stop = min(info.n_samples, start + int(cfg.plot.seconds * fs))
    _, x = read_all(path, cfg.channel, start, stop)
    dets, det = detect_array(x, cfg, template, trace=True)
    raw, filt, mf = det.trace.arrays()
    floors = np.array([det.floor_at(k) or np.nan for k in range(0, len(mf), det.n_win)])
    floor = np.repeat(floors, det.n_win)[:len(mf)]
    t0 = start / fs
    stem = path.stem
    title = f'{path.name}  ({t0:.2f}-{stop / fs:.2f} s)'
    pngs = []

    ping = None
    if cfg.plot.ping < len(dets):
        ping = dets[cfg.plot.ping]
    elif dets:
        ping = next((d for d in dets if not d.flags), dets[0])

    # 1) raw -> filtered ------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    for ax, sig, label in ((axes[0], raw, 'raw (full scale = 1)'),
                           (axes[1], filt, 'filtered (bandpass + notches)')):
        i, v = _minmax(sig)
        ax.plot(t0 + i / fs, v, lw=0.5, color='#3b6fd4')
        ax.set(ylabel=label, xlabel='time in file (s)')
        _style(ax)
    lvl = cfg.detection.clip_level
    top = max(np.abs(raw).max(), 1e-6)
    if top > 0.5 * lvl:
        axes[0].axhline(lvl, color=FLAG_COLOR, ls=':', lw=1)
        axes[0].axhline(-lvl, color=FLAG_COLOR, ls=':', lw=1, label='clip level')
        axes[0].legend(loc='upper right', frameon=False)
    else:
        axes[0].set_ylim(-1.1 * top, 1.1 * top)
        axes[0].text(0.01, 0.95, f'peak {top:.3f} of full scale (far from clipping)',
                     transform=axes[0].transAxes, va='top', fontsize=9)
    axes[0].set_title(f'{title}\nStep 1: raw signal and filtered signal')
    for d in dets:
        for ax in axes[:2]:
            ax.axvline(t0 + d.time_s, color=OK_COLOR if not d.flags else FLAG_COLOR,
                       lw=0.8, alpha=0.5)
    if ping is not None:
        a = max(0, ping.sample_index - int(1e-3 * fs))
        b = min(len(raw), ping.sample_index + int(15e-3 * fs))
        tm = (np.arange(a, b) - ping.sample_pos) / fs * 1e3
        axes[2].plot(tm, raw[a:b] - np.mean(raw[a:b]), lw=0.6, color='#999999', label='raw')
        axes[2].plot(tm, filt[a:b], lw=0.6, color='#3b6fd4', label='filtered')
        axes[2].axvline(0, color='k', lw=0.8, ls='--', label='detected onset')
        axes[2].set(xlabel='time after detected onset (ms)', ylabel='amplitude',
                    title=f'Zoom on ping {ping.ping_index} ({ping.quality})')
        axes[2].legend(loc='upper right', frameon=False)
        _style(axes[2])
    fig.tight_layout()
    pngs.append(_save(fig, out_dir / f'{stem}_1_signal.png'))

    # 2) spectrogram of the first seconds --------------------------------------
    n_spec = min(len(raw), int(cfg.plot.spectrogram_s * fs))
    f, t, S = signal.spectrogram(raw[:n_spec], fs, nperseg=1024, noverlap=512)
    S = 10 * np.log10(S + 1e-30)
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(S, origin='lower', aspect='auto', cmap='magma',
                   vmin=np.percentile(S, 5), vmax=S.max(),
                   extent=[t0, t0 + n_spec / fs, 0, fs / 2000])
    fig.colorbar(im, ax=ax, label='power (dB)')
    for fb in cfg.filter.bandpass_hz:
        ax.axhline(fb / 1000, color='w', ls='--', lw=0.8)
    for fn in cfg.filter.notch_hz:
        ax.axhline(fn / 1000, color='c', ls=':', lw=0.8)
    for d in dets:
        if d.sample_pos < n_spec:
            ax.plot(t0 + d.time_s, fs / 2000 * 0.97, 'v', ms=8,
                    color=OK_COLOR if not d.flags else FLAG_COLOR)
    ax.set(xlabel='time in file (s)', ylabel='frequency (kHz)',
           title=f'{path.name}  ({t0:.2f}-{t0 + n_spec / fs:.2f} s)\nStep 2: spectrogram of '
                 'the raw signal (triangles: detected pings, white dashed: bandpass edges, '
                 'cyan dotted: notches)')
    fig.tight_layout()
    pngs.append(_save(fig, out_dir / f'{stem}_2_spectrogram.png'))

    # 3) matched filter output --------------------------------------------------
    thr = cfg.detection.threshold_db
    env_db = 20 * np.log10(np.abs(mf) / floor + 1e-30)
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={'height_ratios': [3, 2]})
    ax = axes[0]
    i, v = _maxpool(env_db)
    ax.plot(t0 + i / fs, v, lw=0.8, color='#3b6fd4', label='matched-filter envelope')
    ax.axhspan(-10, thr, color='#bbbbbb', alpha=0.25, label=f'below threshold ({thr:g} dB)')
    ax.axhline(thr, color='#777777', ls='--', lw=1)
    for d in dets:
        c = OK_COLOR if not d.flags else FLAG_COLOR
        x_, y_ = t0 + d.peak_index / fs, env_db[d.peak_index]
        ax.plot(x_, y_, 'v', color=c, ms=9)
        ax.annotate(f'#{d.ping_index}  {t0 + d.time_s:.4f} s\nSNR {d.snr_db:.0f} dB, '
                    f'match {d.match:.2f}' + ('' if not d.flags else f'\n{d.quality}'),
                    (x_, y_), xytext=(5, 2), textcoords='offset points', fontsize=8, color=c)
    if det.trace.rejected:
        k = np.array([r['peak_index'] for r in det.trace.rejected])
        best = max(r['match'] for r in det.trace.rejected)
        ax.plot(t0 + k / fs, env_db[k], 'x', color='#555555', ms=7,
                label=f'{len(k)} rejected (loud but not ping-shaped, match <= {best:.2f})')
    top = max([env_db[d.peak_index] for d in dets] + [thr])
    ax.set(xlabel='time in file (s)', ylabel='dB above noise floor', ylim=(-5, top + 15),
           title=f'{title}\nStep 3: matched-filter output: {len(dets)} ping(s) detected '
                 f'(green = ok, red = with warnings)')
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9, edgecolor='none')
    _style(ax)
    ax = axes[1]
    if ping is not None:
        p = ping.peak_index
        a, b = max(0, p - int(8e-3 * fs)), min(len(mf), p + int(12e-3 * fs))
        tm = (np.arange(a, b) - p) / fs * 1e3
        above = np.flatnonzero(env_db[a:p + 1] > thr)
        ax.plot(tm, env_db[a:b], lw=0.8, color='#3b6fd4')
        ax.axhline(thr, color='#777777', ls='--', lw=1, label='threshold')
        if len(above):
            c_ms = tm[above[0]]
            ax.axvspan(c_ms, c_ms + cfg.detection.search_ms, color='#fee08b', alpha=0.4,
                       label=f'search window ({cfg.detection.search_ms:g} ms after the '
                             'first crossing)')
            ax.axvline(c_ms, color='#e08214', lw=1, label='first threshold crossing')
        ax.plot(0, env_db[p], 'v', color=OK_COLOR if not ping.flags else FLAG_COLOR, ms=9,
                label='chosen peak = direct path')
        ax.set(xlabel='time after the chosen peak (ms)', ylabel='dB above noise floor',
               ylim=(-5, env_db[p] + 10),
               title=f'Zoom on ping #{ping.ping_index}: how the peak is chosen '
                     '(after it, everything is ignored for the hold-off time)')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
        _style(ax)
    else:
        ax.set_axis_off()
    fig.tight_layout()
    pngs.append(_save(fig, out_dir / f'{stem}_3_matched.png'))
    return pngs


def plot_template(template: Template, cfg: Config, path) -> Path:
    fs = template.sample_rate
    t = template.samples
    tm = (np.arange(len(t)) - template.onset_index) / fs * 1e3
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.plot(tm, t, lw=0.7, color='#3b6fd4')
    ax.plot(tm, np.abs(template.analytic()), lw=0.8, color='k', alpha=0.6, label='envelope')
    ax.axvline(0, color='k', ls='--', lw=0.8, label='onset')
    ax.set(xlabel='time after onset (ms)', ylabel='amplitude (unit energy)',
           title=f'Template: {template.meta.get("n_pings", "?")} pings averaged')
    ax.legend(frameon=False)
    _style(ax)
    ax = axes[0, 1]
    f, tt, S = signal.spectrogram(t, fs, nperseg=128, noverlap=120, nfft=1024)
    S = 10 * np.log10(S + 1e-30)
    ax.imshow(S, origin='lower', aspect='auto', cmap='magma', vmin=S.max() - 60, vmax=S.max(),
              extent=[tm[0] + tt[0] * 1e3, tm[0] + tt[-1] * 1e3, 0, fs / 2000])
    ax.set(xlabel='time after onset (ms)', ylabel='frequency (kHz)', ylim=(0, 120),
           title='Spectrogram')
    ax = axes[1, 0]
    nfft = 1 << 14
    spec = 20 * np.log10(np.abs(np.fft.rfft(t, nfft)) + 1e-12)
    freqs = np.fft.rfftfreq(nfft, 1 / fs) / 1000
    ax.plot(freqs, spec - spec.max(), lw=0.8, color='#3b6fd4', label='template')
    fr = np.linspace(1000, fs / 2 - 1000, 2000)
    ax.plot(fr / 1000, response_db(design_filter(cfg.filter, fs), fr, fs), lw=0.8,
            color='#999999', ls='--', label='prefilter response')
    ax.axvline(template.center_hz / 1000, color='k', ls=':', lw=0.8,
               label=f'centre {template.center_hz / 1000:.1f} kHz')
    ax.set(xlabel='frequency (kHz)', ylabel='dB', xlim=(0, 120), ylim=(-80, 5),
           title='Spectrum')
    ax.legend(frameon=False)
    _style(ax)
    ax = axes[1, 1]
    R = template.autocorrelation()
    lags = (np.arange(len(R)) - (len(t) - 1)) / fs * 1e3
    ax.plot(lags, 20 * np.log10(np.abs(R) / np.abs(R).max() + 1e-12), lw=0.8, color='k')
    ax.set(xlabel='lag (ms)', ylabel='dB', ylim=(-70, 3),
           title='Autocorrelation envelope: the "ghost peaks" every detection has')
    _style(ax)
    fig.tight_layout()
    return _save(fig, Path(path))
