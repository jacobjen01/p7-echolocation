#!/usr/bin/env python3
"""
Compare a C++ detections CSV with the Python reference.

    compare_detections.py results/detections.csv detections_cpp.csv
    compare_detections.py results/detections.csv node.csv --ref-file quiet_1s.wav

Pings are paired by file (base name) and position (within 2 samples). A CSV
from the chirp_detector node has a mic_id column instead of file: then every
mic is compared with the reference rows of --ref-file (default: the only file
in the reference).

PASS (exit code 0) means: the same pings, and for every pair
  |sample_pos| difference  <= --pos-tol   (default 0.01 sample)
  |snr_db|, |pslr_db|       <= 0.01 dB
  |match|                   <= 0.001
  same clipped / clipped_samples / quality flags
(values in the CSVs are rounded, so tiny differences can appear as one digit).
"""

import argparse
from collections import defaultdict
import csv
import math
import os
import sys


def load(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def num(text):
    return float(text) if text not in ('', None) else math.nan


def by_key(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    for rows_ in groups.values():
        rows_.sort(key=lambda r: float(r['sample_pos']))
    return groups


def pair(ref, test, tol=2.0):
    """Pair two position-sorted lists; return pairs, missing (ref only), extra (test only)."""
    i = j = 0
    pairs, missing, extra = [], [], []
    while i < len(ref) and j < len(test):
        a, b = float(ref[i]['sample_pos']), float(test[j]['sample_pos'])
        if abs(a - b) <= tol:
            pairs.append((ref[i], test[j]))
            i += 1
            j += 1
        elif a < b:
            missing.append(ref[i])
            i += 1
        else:
            extra.append(test[j])
            j += 1
    return pairs, missing + ref[i:], extra + test[j:]


def diff(pairs, column):
    values = [abs(num(a[column]) - num(b[column])) for a, b in pairs]
    values = [v for v in values if not math.isnan(v)]
    return max(values) if values else 0.0


def compare(name, ref, test, args):
    pairs, missing, extra = pair(ref, test)
    stats = {
        'pos': diff(pairs, 'sample_pos'), 'snr': diff(pairs, 'snr_db'),
        'match': diff(pairs, 'match'), 'pslr': diff(pairs, 'pslr_db'),
        'interval': diff(pairs, 'interval_samples'),
    }
    flag_diff = [(a['sample_pos'], a['quality'], b['quality']) for a, b in pairs
                 if a['quality'] != b['quality'] or a['clipped'] != b['clipped']
                 or a['clipped_samples'] != b['clipped_samples']]
    ok = (not missing and not extra and not flag_diff and stats['pos'] <= args.pos_tol
          and stats['snr'] <= 0.0101 and stats['pslr'] <= 0.0101
          and stats['match'] <= 0.00101)
    print(f'{"PASS" if ok else "FAIL"}  {name:50s} ref {len(ref):3d}  test {len(test):3d}  '
          f'paired {len(pairs):3d}  missing {len(missing)}  extra {len(extra)}  '
          f'max diff: pos {stats["pos"]:.4f}  snr {stats["snr"]:.3f}  '
          f'match {stats["match"]:.4f}  pslr {stats["pslr"]:.3f}  '
          f'interval {stats["interval"]:.4f}')
    for row in missing[:5]:
        print(f'        missing in test: sample_pos {row["sample_pos"]} ({row["quality"]})')
    for row in extra[:5]:
        print(f'        extra in test:   sample_pos {row["sample_pos"]} ({row["quality"]})')
    for pos, qa, qb in flag_diff[:5]:
        print(f'        flags differ at {pos}: reference "{qa}", test "{qb}"')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('reference', help='Python detections.csv')
    p.add_argument('test', help='C++ CSV (detect_wav or chirp_detector csv_path)')
    p.add_argument('--ref-file', help='reference file to compare node mics with')
    p.add_argument('--pos-tol', type=float, default=0.01)
    args = p.parse_args()

    ref = by_key(load(args.reference), lambda r: os.path.basename(r['file']))
    test_rows = load(args.test)
    results = []
    if test_rows and 'mic_id' in test_rows[0]:
        name = args.ref_file or (list(ref)[0] if len(ref) == 1 else None)
        if name is None or os.path.basename(name) not in ref:
            sys.exit('node CSV: say which reference file the mics replayed (--ref-file)')
        for mic, rows in sorted(by_key(test_rows, lambda r: r['mic_id']).items()):
            results.append(compare(f'{mic} vs {name}', ref[os.path.basename(name)], rows, args))
    else:
        test = by_key(test_rows, lambda r: os.path.basename(r['file']))
        for name in sorted(set(ref) | set(test)):
            results.append(compare(name, ref.get(name, []), test.get(name, []), args))
    print(f'\n{sum(results)} of {len(results)} compared streams PASS')
    return 0 if results and all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
