#Feed a recorded bag through EchoScanner as the live node would, without ROS. Checks and times it.
#python -m p7_echo_scan.replay_bag <bag folder> <model dir> [--session <step 1 .h5> --processed <step 2 .h5>]
#With the step 1 session and step 2 processed files of the same bag it compares the live sync and images with the
#offline ones. Needs: pip install rosbags h5py.
import argparse
import time
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

from p7_echo_scan.scanner import EchoScanner


def messages(bag):
    typestore = get_typestore(Stores.ROS2_JAZZY)
    with Reader(Path(bag)) as reader:
        connections = [c for c in reader.connections if c.topic in ("/recordings", "/odom")]
        for c in connections:
            if c.msgtype not in typestore.fielddefs:
                typestore.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        for c, _, raw in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(raw, c.msgtype)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if c.topic == "/odom":
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                yield "odom", (stamp, p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
            else:
                yield "audio", ([r.first_sample for r in msg.recordings], [r.data for r in msg.recordings], stamp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bag")
    parser.add_argument("model_dir")
    parser.add_argument("--session", help="step 1 session file of this bag")
    parser.add_argument("--processed", help="step 2 processed file of this bag")
    args = parser.parse_args()
    scanner = EchoScanner(args.model_dir)
    times, directs, images, scans, seconds, poses = [], [], [], [], [], []
    for topic, msg in messages(args.bag):
        if topic == "odom":
            scanner.odom.append(msg)
            continue
        scanner.add(*msg)
        while (chirp := scanner.next_chirp()) is not None:
            start = time.perf_counter()
            ping = scanner.sync(chirp)
            direct = scanner.direct()
            if direct is None:
                continue
            t = scanner.chirp_time(chirp)
            poses.append(scanner.pose_at(t))
            ranges, sigma = scanner.scan(ping, direct, 20.0, poses[-1])
            seconds.append(time.perf_counter() - start)
            times.append(t)
            directs.append(direct)
            images.append(scanner.images[0])
            scans.append(ranges)
    scans = np.array(scans)
    print(f"{scanner.pings} pings found, {len(scans)} scans (after {len(times) and scanner.pings - len(scans)} warm-up pings)")
    print(f"per scan: median {1000 * np.median(seconds):.0f} ms, 95% {1000 * np.percentile(seconds, 95):.0f} ms")
    print(f"directions reported per scan: median {np.median(np.isfinite(scans).sum(axis=1)):.0f} of 64")
    if args.session and args.processed:
        import h5py
        from echo_core.frontend import session_templates
        with h5py.File(args.session) as f:
            t_off = f["t_chirp"][:]
            pose_off = f["pose"][:] if "pose" in f else None
            _, direct_off, _ = session_templates(f["audio"])
        with h5py.File(args.processed) as f:
            image_off = f["image"][:].astype(np.float32)
        match = np.abs(t_off[None] - np.array(times)[:, None]).argmin(axis=1)
        close = np.abs(t_off[match] - np.array(times)) < 0.02
        rel = lambda d: d - d[:, :1]  #between-mic differences, independent of where the window starts
        same = np.abs(rel(np.array(directs)[close]) - rel(direct_off[match[close]])) <= 1
        print(f"{close.sum()} of {len(times)} live pings matched to offline pings")
        print(f"live sync equals offline sync (within 1 sample) per mic: {np.round(100 * same.mean(axis=0)).astype(int)} %")
        corr = [np.corrcoef(a.ravel(), image_off[j].ravel())[0, 1] for a, j in zip(np.array(images)[close], match[close])]
        print(f"image correlation live vs offline: median {np.median(corr):.3f}, 5th percentile {np.percentile(corr, 5):.3f}")
        if pose_off is not None:  #motion models: live /odom pose per ping vs the one step 1 gave training
            diff = np.abs(np.array(poses)[close] - pose_off[match[close]])
            print(f"pose live vs offline: max {diff[:, :2].max() * 100:.1f} cm, {np.degrees(diff[:, 2].max()):.2f} deg")


if __name__ == "__main__":
    main()
