"""
Command-line tool: ``ping_detect run | build-template | export-template | plot``.

Examples (from the repository root, without installing anything)::

    python3 -m p7_ping_detector run recordings/ --out results/
    python3 -m p7_ping_detector run recordings/quiet_1s.wav --plot
    python3 -m p7_ping_detector build-template recordings/quiet_1s.wav
    python3 -m p7_ping_detector plot recordings/pings_book.wav --ping 2

(``PYTHONPATH=src/p7_ping_detector`` is needed unless the package is
installed with ``pip install -e src/p7_ping_detector`` or ``colcon build``.)
"""

import argparse
import fnmatch
from pathlib import Path
import sys
import time

from .config import Config, ConfigError, default_config_path, load_config
from .detect import PingDetector
from .report import (CsvWriter, dataset_summary, DETECTION_COLUMNS, detection_row,
                     FileResult, format_summary_table, SUMMARY_COLUMNS, write_json)
from .template import Template
from .wavio import read_blocks, wav_info


def find_wavs(inputs, cfg: Config):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            cand = sorted(q for q in p.rglob('*') if q.suffix.lower() == '.wav')
            files += [q for q in cand
                      if not any(fnmatch.fnmatch(q.name, pat) for pat in cfg.exclude)]
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f'{p} does not exist')
    return files


def process_file(path: Path, cfg: Config, template: Template) -> FileResult:
    """Detect all pings in one file, reading it block by block."""
    try:
        info = wav_info(path)
    except Exception as e:  # unreadable or not a WAV file
        return FileResult(str(path), 'error', note=str(e))
    res = FileResult(str(path), 'ok', info.duration_s, info.sample_rate)
    if info.sample_rate != cfg.sample_rate:
        res.status = 'wrong_sample_rate'
        res.note = f'{info.sample_rate} Hz, expected {cfg.sample_rate} Hz'
        return res
    if info.channels > 1:
        res.note = f'{info.channels} channels, using channel {cfg.channel}'
    det = PingDetector(cfg, template)
    block = max(1, int(cfg.detection.block_s * cfg.sample_rate))
    for _, x in read_blocks(path, block, cfg.channel):
        res.detections += det.process(x)
    res.detections += det.flush()
    if not res.detections:
        res.status = 'no_pings'
    return res


def _load(args):
    cfg = load_config(args.config or default_config_path())
    tpl_path = Path(args.template) if getattr(args, 'template', None) else cfg.template_path()
    return cfg, tpl_path


def cmd_run(args) -> int:
    cfg, tpl_path = _load(args)
    template = Template.load(tpl_path)
    files = find_wavs(args.inputs, cfg)
    if not files:
        print('no WAV files found')
        return 1
    out = Path(args.out)
    print(f'{len(files)} file(s), template {tpl_path}, results in {out}/')
    det_csv = CsvWriter(out / 'detections.csv', DETECTION_COLUMNS)
    results = []
    try:
        for i, path in enumerate(files, 1):
            t = time.time()
            res = process_file(path, cfg, template)
            name = str(path)
            res.file = name
            for d in res.detections:
                det_csv.write(detection_row(name, d, cfg.sample_rate))
            results.append(res)
            s = res.summary_row()
            print(f'[{i}/{len(files)}] {path.name}: {res.status}, {s["n_pings"]} pings '
                  f'({s["n_flagged"]} flagged) in {time.time() - t:.1f} s'
                  + (f'  [{res.note}]' if res.note else ''))
            if args.plot and res.status == 'ok':
                from .plot import plot_file
                plot_file(path, cfg, template, out / 'plots')
    finally:
        det_csv.close()
    sum_csv = CsvWriter(out / 'file_summary.csv', SUMMARY_COLUMNS)
    for r in results:
        sum_csv.write(r.summary_row())
    sum_csv.close()
    summary = dataset_summary(results, cfg.detection.expected_period_s)
    write_json(out / 'dataset_summary.json', summary)
    print()
    print(format_summary_table(results, summary))
    print(f'\nwrote {out}/detections.csv, file_summary.csv, dataset_summary.json'
          + (', plots/' if args.plot else ''))
    return 0


def cmd_build(args) -> int:
    from .build import build_template
    from .plot import plot_template
    cfg, _ = _load(args)
    out = Path(args.out) if args.out else cfg.template_path()
    print(f'building template from {len(args.inputs)} file(s)')
    tpl = build_template(args.inputs, cfg)
    tpl.save(out)
    png = plot_template(tpl, cfg, out.with_suffix('.png'))
    from .export import export_template_yaml
    yml = export_template_yaml(tpl, out.with_suffix('.yaml'))
    print(f'template: {len(tpl)} samples ({len(tpl) / tpl.sample_rate * 1e3:.2f} ms), '
          f'onset at sample {tpl.onset_index}, centre {tpl.center_hz / 1000:.1f} kHz, '
          f'filter delay {tpl.filter_delay_samples:.2f} samples')
    print(f'saved {out}, {png} and {yml} (for the C++ detector)')
    return 0


def cmd_export(args) -> int:
    from .export import export_template_yaml
    cfg, tpl_path = _load(args)
    tpl_path = Path(args.template) if args.template else tpl_path
    out = Path(args.out) if args.out else tpl_path.with_suffix('.yaml')
    print(f'saved {export_template_yaml(Template.load(tpl_path), out)}')
    return 0


def cmd_plot(args) -> int:
    from .plot import plot_file
    cfg, tpl_path = _load(args)
    if args.start is not None:
        cfg.plot.start_s = args.start
    if args.seconds is not None:
        cfg.plot.seconds = args.seconds
    if args.ping is not None:
        cfg.plot.ping = args.ping
    template = Template.load(tpl_path)
    for f in args.inputs:
        for png in plot_file(f, cfg, template, args.out):
            print(f'saved {png}')
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='ping_detect', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', help='YAML config (default: the one shipped with the package)')
    sub = p.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('run', help='detect pings in WAV files / folders, write CSVs')
    r.add_argument('inputs', nargs='+', help='WAV files or folders (searched recursively)')
    r.add_argument('--out', default='results', help='output folder (default: results)')
    r.add_argument('--template', help='template .npz (default: from config)')
    r.add_argument('--plot', action='store_true', help='also save diagnostic plots')

    b = sub.add_parser('build-template', help='average clean pings into a template')
    b.add_argument('inputs', nargs='+', help='WAV files with clean, unclipped pings')
    b.add_argument('--out', help='output .npz (default: the template path in the config)')

    e = sub.add_parser('export-template', help='write a template as YAML for the C++ detector')
    e.add_argument('template', nargs='?', help='template .npz (default: from config)')
    e.add_argument('--out', help='output .yaml (default: next to the .npz)')

    pl = sub.add_parser('plot', help='diagnostic plots for one or more files')
    pl.add_argument('inputs', nargs='+')
    pl.add_argument('--out', default='results/plots')
    pl.add_argument('--template', help='template .npz (default: from config)')
    pl.add_argument('--start', type=float, help='excerpt start (s)')
    pl.add_argument('--seconds', type=float, help='excerpt length (s)')
    pl.add_argument('--ping', type=int, help='which ping in the excerpt to zoom in on')

    args = p.parse_args(argv)
    try:
        commands = {'run': cmd_run, 'build-template': cmd_build, 'export-template': cmd_export,
                    'plot': cmd_plot}
        return commands[args.cmd](args)
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
