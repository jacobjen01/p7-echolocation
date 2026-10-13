"""CSV output and per-file / dataset summaries."""

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .detect import Detection

DETECTION_COLUMNS = ['file', 'ping_index', 'sample_index', 'sample_pos', 'time_s', 'snr_db',
                     'match', 'pslr_db', 'clipped', 'clipped_samples', 'interval_samples',
                     'interval_ms', 'missed_before', 'quality']

SUMMARY_COLUMNS = ['file', 'status', 'duration_s', 'sample_rate', 'n_pings', 'n_ok',
                   'n_flagged', 'n_clipped', 'n_missed_est', 'snr_db_median', 'snr_db_min',
                   'interval_ms_mean', 'interval_ms_std', 'interval_ms_min',
                   'interval_ms_max', 'note']


@dataclass
class FileResult:
    file: str
    status: str                      # ok | no_pings | wrong_sample_rate | error
    duration_s: float = 0.0
    sample_rate: int = 0
    detections: List[Detection] = field(default_factory=list)
    note: str = ''

    def summary_row(self) -> dict:
        dets = self.detections
        iv = np.array([d.interval_samples for d in dets if d.interval_samples is not None
                       and d.missed_before == 0], float)
        iv_ms = iv / self.sample_rate * 1e3 if self.sample_rate else iv
        snr = np.array([d.snr_db for d in dets], float)
        r = {
            'file': self.file, 'status': self.status,
            'duration_s': round(self.duration_s, 3), 'sample_rate': self.sample_rate,
            'n_pings': len(dets),
            'n_ok': sum(1 for d in dets if not d.flags),
            'n_flagged': sum(1 for d in dets if d.flags),
            'n_clipped': sum(1 for d in dets if d.clipped),
            'n_missed_est': sum(d.missed_before for d in dets),
            'snr_db_median': _r(np.median(snr)) if len(snr) else '',
            'snr_db_min': _r(snr.min()) if len(snr) else '',
            'interval_ms_mean': _r(iv_ms.mean(), 4) if len(iv) else '',
            'interval_ms_std': _r(iv_ms.std(), 4) if len(iv) > 1 else '',
            'interval_ms_min': _r(iv_ms.min(), 4) if len(iv) else '',
            'interval_ms_max': _r(iv_ms.max(), 4) if len(iv) else '',
            'note': self.note,
        }
        return r


def _r(v, nd=2):
    return round(float(v), nd)


def detection_row(file: str, d: Detection, fs: int) -> dict:
    iv = d.interval_samples
    return {
        'file': file, 'ping_index': d.ping_index, 'sample_index': d.sample_index,
        'sample_pos': f'{d.sample_pos:.3f}', 'time_s': f'{d.time_s:.7f}',
        'snr_db': f'{d.snr_db:.2f}', 'match': f'{d.match:.3f}',
        'pslr_db': '' if np.isnan(d.pslr_db) else f'{d.pslr_db:.2f}',
        'clipped': 'yes' if d.clipped else 'no', 'clipped_samples': d.clipped_samples,
        'interval_samples': '' if iv is None else f'{iv:.3f}',
        'interval_ms': '' if iv is None else f'{iv / fs * 1e3:.4f}',
        'missed_before': d.missed_before, 'quality': d.quality,
    }


class CsvWriter:
    """Writes detections as they come, so a crash keeps earlier files."""

    def __init__(self, path: Path, columns: List[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, 'w', newline='')
        self.writer = csv.DictWriter(self.fh, fieldnames=columns)
        self.writer.writeheader()

    def write(self, row: dict):
        self.writer.writerow(row)
        self.fh.flush()

    def close(self):
        self.fh.close()


def dataset_summary(results: List[FileResult], expected_period_s: float) -> dict:
    dets = [d for r in results for d in r.detections]
    flags = {}
    for d in dets:
        for f in d.flags:
            flags[f] = flags.get(f, 0) + 1
    jitter = []
    for r in results:
        for d in r.detections:
            if d.interval_samples is not None and d.missed_before == 0 and r.sample_rate:
                jitter.append((d.interval_samples / r.sample_rate - expected_period_s) * 1e3)
    jitter = np.array(jitter)
    statuses = {}
    for r in results:
        statuses[r.status] = statuses.get(r.status, 0) + 1
    out = {
        'n_files': len(results), 'files_by_status': statuses,
        'n_pings': len(dets), 'n_ok': sum(1 for d in dets if not d.flags),
        'n_flagged': sum(1 for d in dets if d.flags), 'flags': flags,
        'n_missed_est': sum(d.missed_before for d in dets),
    }
    if len(jitter):
        out['interval_minus_period_ms'] = {
            'mean': _r(jitter.mean(), 4), 'std': _r(jitter.std(), 4),
            'min': _r(jitter.min(), 4), 'max': _r(jitter.max(), 4)}
    return out


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def format_summary_table(results: List[FileResult], summary: Optional[dict] = None) -> str:
    lines = [f'{"file":52s} {"status":>8s} {"pings":>5s} {"ok":>4s} {"flag":>4s} '
             f'{"clip":>4s} {"miss":>4s} {"SNR dB":>7s} {"interval ms (mean +- std)":>26s}']
    for r in results:
        s = r.summary_row()
        iv = (f'{s["interval_ms_mean"]:.3f} +- {s["interval_ms_std"]:.3f}'
              if s['interval_ms_std'] != '' else '')
        snr = f'{s["snr_db_median"]:.1f}' if s['snr_db_median'] != '' else ''
        lines.append(f'{r.file[-52:]:52s} {r.status[:8]:>8s} {s["n_pings"]:5d} {s["n_ok"]:4d} '
                     f'{s["n_flagged"]:4d} {s["n_clipped"]:4d} {s["n_missed_est"]:4d} '
                     f'{snr:>7s} {iv:>26s}')
    if summary:
        lines.append('')
        lines.append(f'TOTAL: {summary["n_pings"]} pings in {summary["n_files"]} files, '
                     f'{summary["n_ok"]} ok, {summary["n_flagged"]} flagged '
                     f'{summary["flags"] or ""}, ~{summary["n_missed_est"]} missed')
        if 'interval_minus_period_ms' in summary:
            j = summary['interval_minus_period_ms']
            lines.append(f'interval - expected period: mean {j["mean"]:+.3f} ms, '
                         f'std {j["std"]:.3f} ms, range [{j["min"]:+.3f}, {j["max"]:+.3f}] ms')
    return '\n'.join(lines)
