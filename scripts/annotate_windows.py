#!/usr/bin/env python3
"""Mark which parts of a bag have windows in view, then split the bag in two.

A continuous recording is one bag folder with several .mcap files (one per
60 s, see record_bag_split.sh). Two modes:

  per file (default)  marking a window marks that whole 60 s file
  --per-second        mark single 1 s camera snapshots instead

Step 1 - annotate (opens a window with all Spot cameras, one snapshot/second):
    ./annotate_windows.py annotate <bag_dir> [--per-second]

    d / Right / Space   next snapshot
    a / Left            previous snapshot
    l / j               next / previous file
    w                   per file:   toggle WINDOW on this file, go to next file
                        per second: toggle WINDOW on this snapshot, go to next
    W  (shift+w)        per second only: mark every snapshot from the last
                        one you pressed w on up to here (quick ranges)
    q / Esc             quit (labels are saved after every change)

    Labels are saved next to the bag, so you can quit and continue later:
      <bag_dir>.window_labels.json             (per file)
      <bag_dir>.window_labels_per_second.json  (per second)

Step 2 - export (use the same mode you annotated with):
    ./annotate_windows.py export <bag_dir> [--per-second]

    Writes <bag_dir>_no_windows/ and <bag_dir>_windows/.
      per file:   each input file goes whole into one of them (one output
                  .mcap per input file).
      per second: every message goes to the output of the camera snapshot
                  nearest to it in time; outputs are split every 60 s.
    Latched topics (/tf_static, robot description, imu_info, ...), which are
    only in the first file, are copied into both so each bag works on its own.
"""

import argparse
import bisect
import json
import os
import sys

import cv2
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from view_spot_cams import LAYOUT, ROTATE, compose  # noqa: E402

CAMS = [cam for row in LAYOUT for cam in row]
CAM_TOPIC = '/spot/camera/{}_fisheye_image/compressed'
WINDOW = 'Annotate windows'

# OpenCV key codes (waitKeyEx) for arrow keys on Linux GTK/Qt
KEY_LEFT, KEY_RIGHT = 65361, 65363


# ---------------------------------------------------------------- bag helpers

def bag_info(bag):
    return yaml.safe_load(open(os.path.join(bag, 'metadata.yaml')))['rosbag2_bagfile_information']


def bag_files(bag):
    """The bag's .mcap files in recording order (names relative to bag)."""
    return [os.path.basename(f) for f in bag_info(bag)['relative_file_paths']]


def open_reader(uri, storage, topics=None):
    """uri can be the bag folder or a single file inside it."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=storage),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    if topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return reader


def latched_topics(bag):
    """Topics published once and latched (transient_local with only a few
    messages, e.g. /tf_static). /rosout is also transient_local but is a
    normal stream, hence the message-count check."""
    latched = set()
    for t in bag_info(bag)['topics_with_message_count']:
        tm = t['topic_metadata']
        qos = tm.get('offered_qos_profiles') or []
        if isinstance(qos, str):  # older rosbag2 stored this as a yaml string
            qos = yaml.safe_load(qos) or []
        if t.get('message_count', 0) <= 5 and \
                any(q.get('durability') == 'transient_local' for q in qos):
            latched.add(tm['name'])
    return latched


def load_snapshots(bag):
    """Read the camera topics file by file. Returns a list of snapshots, each
    {'file': index into bag_files, 't': ns, 'imgs': {cam: jpeg_bytes}}."""
    storage = bag_info(bag)['storage_identifier']
    files = bag_files(bag)
    topic_to_cam = {CAM_TOPIC.format(c): c for c in CAMS}
    snapshots = []
    for fi, name in enumerate(files):
        print(f'\rReading camera images: file {fi + 1}/{len(files)}', end='', flush=True)
        reader = open_reader(os.path.join(bag, name), storage, list(topic_to_cam))
        per_cam = {c: [] for c in CAMS}
        while reader.has_next():
            topic, data, t = reader.read_next()
            per_cam[topic_to_cam[topic]].append((t, deserialize_message(data, CompressedImage).data))

        # Camera with the most frames is the snapshot clock (ties -> first in
        # CAMS, so annotate and export agree); for the others take the frame
        # closest in time.
        ref = max(CAMS, key=lambda c: len(per_cam[c]))
        for t, _ in per_cam[ref]:
            imgs = {}
            for cam in CAMS:
                lst = per_cam[cam]
                if not lst:
                    continue
                ts = [x[0] for x in lst]
                i = bisect.bisect_left(ts, t)
                best = min((j for j in (i - 1, i) if 0 <= j < len(lst)),
                           key=lambda j: abs(ts[j] - t))
                if abs(ts[best] - t) < 0.6e9:
                    imgs[cam] = lst[best][1]
            snapshots.append({'file': fi, 't': t, 'imgs': imgs})
    print()
    if not snapshots:
        sys.exit(f'No Spot camera images found in {bag}')
    return snapshots


# --------------------------------------------------------------------- labels
# Marked items are file names (per file) or snapshot times in ns (per second).

def labels_path(bag, per_second):
    suffix = '.window_labels_per_second.json' if per_second else '.window_labels.json'
    return bag.rstrip('/') + suffix


def load_labels(bag, per_second):
    path = labels_path(bag, per_second)
    if not os.path.exists(path):
        return set()
    data = json.load(open(path))
    return set(data['window_snapshot_times_ns'] if per_second else data['window_files'])


def save_labels(bag, per_second, marked, snaps=None):
    data = {'bag': os.path.basename(bag.rstrip('/'))}
    if per_second:
        data['window_snapshot_times_ns'] = sorted(marked)
        data['num_snapshots'] = len(snaps)
    else:
        files = bag_files(bag)
        data['window_files'] = [f for f in files if f in marked]
        data['no_window_files'] = [f for f in files if f not in marked]
    path = labels_path(bag, per_second)
    json.dump(data, open(path + '.tmp', 'w'), indent=1)
    os.replace(path + '.tmp', path)


# ------------------------------------------------------------------- annotate

def decode(jpeg, cam):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is not None and cam in ROTATE:
        img = cv2.rotate(img, ROTATE[cam])
    return img


def render(snaps, files, marked, key_of, per_second, i, tile_h):
    snap = snaps[i]
    fi = snap['file']
    imgs = {cam: decode(jpeg, cam) for cam, jpeg in snap['imgs'].items()}
    view = compose(imgs, tile_h)
    h, w = view.shape[:2]
    is_window = key_of(i) in marked

    # Red frame around the picture when this file/snapshot is marked
    if is_window:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)

    # Position inside the current file
    in_file = [k for k, s in enumerate(snaps) if s['file'] == fi]
    pos = in_file.index(i)
    t_rel = (snap['t'] - snaps[in_file[0]]['t']) / 1e9

    bar = np.full((70, w, 3), 30, np.uint8)
    status = (f'file {fi + 1}/{len(files)} ({files[fi]})   '
              f'snapshot {pos + 1}/{len(in_file)}  t = {t_rel:4.0f} s   '
              + ('WINDOW' if is_window else 'no window'))
    cv2.putText(bar, status, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255) if is_window else (200, 200, 200), 2)
    if per_second:
        help_text = (f'PER SECOND   w: window + next   W: range   a/d: prev/next   '
                     f'j/l: prev/next file   q: quit   ({len(marked)} snapshots marked)')
    else:
        help_text = (f'PER FILE   w: window on this file + next file   a/d: prev/next snapshot   '
                     f'j/l: prev/next file   q: quit   ({len(marked)} files marked)')
    cv2.putText(bar, help_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    # Timeline (red = window), white = file boundaries, yellow = current
    timeline = np.full((16, w, 3), 70, np.uint8)
    n = len(snaps)
    for k in range(n):
        if key_of(k) in marked:
            timeline[:, k * w // n:(k + 1) * w // n + 1] = (0, 0, 255)
    for k in range(1, n):
        if snaps[k]['file'] != snaps[k - 1]['file']:
            timeline[:, k * w // n] = (255, 255, 255)
    cx = int((i + 0.5) * w / n)
    timeline[:, max(cx - 1, 0):cx + 2] = (0, 255, 255)
    return np.vstack([view, timeline, bar])


def annotate(bag, per_second, scale):
    bag = bag.rstrip('/')
    files = bag_files(bag)
    snaps = load_snapshots(bag)

    if per_second:
        def key_of(k):
            return snaps[k]['t']
        valid = {s['t'] for s in snaps}
    else:
        def key_of(k):
            return files[snaps[k]['file']]
        valid = set(files)
    marked = load_labels(bag, per_second) & valid
    unit = 'snapshots' if per_second else 'files'
    print(f'{len(files)} files, {len(snaps)} snapshots, {len(marked)} {unit} already marked. '
          f'Labels: {labels_path(bag, per_second)}')

    def jump_file(i, step):
        fi = snaps[i]['file'] + step
        while 0 <= fi < len(files):
            k = next((k for k, s in enumerate(snaps) if s['file'] == fi), None)
            if k is not None:
                return k
            fi += step
        return i

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    i, anchor = 0, None
    tile_h = int(240 * scale)
    while True:
        cv2.imshow(WINDOW, render(snaps, files, marked, key_of, per_second, i, tile_h))
        key = cv2.waitKeyEx(50)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        ch = chr(key & 0xFF) if key < 256 else ''
        changed = False
        if key == 27 or ch == 'q':
            break
        elif ch in ('d', ' ') or key == KEY_RIGHT:
            i = min(i + 1, len(snaps) - 1)
        elif ch == 'a' or key == KEY_LEFT:
            i = max(i - 1, 0)
        elif ch == 'l':
            i = jump_file(i, +1)
        elif ch == 'j':
            i = jump_file(i, -1)
        elif ch == 'w':
            marked ^= {key_of(i)}
            changed = True
            if per_second:
                anchor = i
                i = min(i + 1, len(snaps) - 1)
            else:
                i = jump_file(i, +1)
        elif ch == 'W' and per_second:
            lo, hi = sorted((i if anchor is None else anchor, i))
            marked |= {key_of(k) for k in range(lo, hi + 1)}
            anchor = i
            changed = True
        if changed:
            save_labels(bag, per_second, marked, snaps)

    cv2.destroyAllWindows()
    save_labels(bag, per_second, marked, snaps)
    print(f'Saved: {len(marked)} {unit} marked as window -> {labels_path(bag, per_second)}')
    print(f'Next: {sys.argv[0]} export {bag}{" --per-second" if per_second else ""}')


# --------------------------------------------------------------------- export

def open_writers(bag, storage, split_seconds=0):
    outputs = {False: f'{bag}_no_windows', True: f'{bag}_windows'}
    for out in outputs.values():
        if os.path.exists(out):
            sys.exit(f"'{out}' already exists; remove it first.")
    topics = open_reader(bag, storage).get_all_topics_and_types()
    writers = {}
    for flag, out in outputs.items():
        w = rosbag2_py.SequentialWriter()
        w.open(rosbag2_py.StorageOptions(uri=out, storage_id=storage,
                                         max_bagfile_duration=split_seconds),
               rosbag2_py.ConverterOptions('cdr', 'cdr'))
        for tm in topics:
            w.create_topic(tm)
        writers[flag] = w
    return outputs, writers


def export(bag, per_second):
    bag = bag.rstrip('/')
    if not os.path.exists(labels_path(bag, per_second)):
        sys.exit(f'No labels found ({labels_path(bag, per_second)}). '
                 f'Run "annotate{" --per-second" if per_second else ""}" first.')
    marked = load_labels(bag, per_second)
    files = bag_files(bag)
    storage = bag_info(bag)['storage_identifier']
    latched = latched_topics(bag)
    counts = {False: 0, True: 0}

    if per_second:
        # Every message goes with the snapshot nearest in time. Boundaries are
        # halfway between snapshots: message t belongs to snapshot k where
        # bounds[k-1] <= t < bounds[k].
        snaps = load_snapshots(bag)
        times = [s['t'] for s in snaps]
        is_window = [t in marked for t in times]
        bounds = [(a + b) // 2 for a, b in zip(times, times[1:])]
        outputs, writers = open_writers(bag, storage, split_seconds=60)
        print(f'Writing {outputs[False]} and {outputs[True]} ...')
        reader = open_reader(bag, storage)
        while reader.has_next():
            topic, data, t = reader.read_next()
            targets = (False, True) if topic in latched else \
                (is_window[bisect.bisect_right(bounds, t)],)
            for flag in targets:
                writers[flag].write(topic, data, t)
                counts[flag] += 1
        summary = f'Snapshots: {len(times) - sum(is_window)} without windows, {sum(is_window)} with windows'
    else:
        outputs, writers = open_writers(bag, storage)
        has_data = {False: False, True: False}
        for name in files:
            flag = name in marked
            print(f'  {name} -> {os.path.basename(outputs[flag])}')
            # One output file per input file
            if has_data[flag]:
                writers[flag].split_bagfile()
            reader = open_reader(os.path.join(bag, name), storage)
            while reader.has_next():
                topic, data, t = reader.read_next()
                if topic in latched:
                    # Not counted as file content, so they don't trigger a
                    # split and end up in a tiny file of their own.
                    for f in writers:
                        writers[f].write(topic, data, t)
                        counts[f] += 1
                else:
                    writers[flag].write(topic, data, t)
                    counts[flag] += 1
                    has_data[flag] = True
        n_win = len(marked & set(files))
        summary = f'Files: {len(files) - n_win} without windows, {n_win} with windows'

    for w in writers.values():
        w.close()
    print(summary)
    for flag, out in outputs.items():
        print(f'  {out}: {counts[flag]} messages')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('annotate', help='look at the cameras and mark windows')
    a.add_argument('bag')
    a.add_argument('--per-second', action='store_true',
                   help='mark single 1 s snapshots instead of whole 60 s files')
    a.add_argument('--scale', type=float, default=1.5, help='image size (default 1.5)')
    e = sub.add_parser('export', help='write <bag>_no_windows and <bag>_windows')
    e.add_argument('bag')
    e.add_argument('--per-second', action='store_true',
                   help='use the per-second labels instead of per-file')
    args = p.parse_args()

    if args.cmd == 'annotate':
        annotate(args.bag, args.per_second, args.scale)
    else:
        export(args.bag, args.per_second)


if __name__ == '__main__':
    main()
