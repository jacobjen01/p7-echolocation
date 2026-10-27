#Step 1: ROS 2 bags (RAW_BAG_DIR, one folder each) -> one session file per bag, SESSION_DIR/<bag>.h5.
#NOT TESTED on real bags yet. Expect small fixes the first time.
#Session file, N pings: audio int16 [N, 7, 19200], t_chirp float64 [N] (s, ROS time),
#mic_offsets float32 [N, 7] (s), lidar_ranges / lidar_angles float32 [N, B] (m / rad, array frame,
#NaN = no return), pose float32 [N, 3] (x m, y m, yaw rad).
#Attrs: location, session, temperature_c (NaN if unknown), sample_rate_hz, created.
#Raw audio is kept, so echo_core can change later without re-recording.
import argparse
import datetime
import glob
import math
import os

import h5py
import numpy as np

import config

try:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
except ImportError:
    raise SystemExit("Step 1 needs rosbags: pip install rosbags")


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9  #ROS stamp -> seconds


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))  #quaternion -> yaw, rad


def pose_matrix(x, y, yaw):
    #3x3 matrix moving 2D points from a child frame into its parent frame
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]])


def lidar_to_array(transforms):
    #/tf_static transforms -> 3x3 matrix from LIDAR_FRAME to ARRAY_FRAME.
    #Works for parent-child and for siblings under a shared frame such as base_link.
    parent = {}  #child -> (parent, child-to-parent matrix)
    for t in transforms:
        p, q = t.transform.translation, t.transform.rotation
        parent[t.child_frame_id] = (t.header.frame_id, pose_matrix(p.x, p.y, yaw_of(q)))

    def to_root(frame):
        matrix = np.eye(3)
        while frame in parent:
            frame, step = parent[frame]
            matrix = step @ matrix
        return frame, matrix

    array_root, array_to_root = to_root(config.ARRAY_FRAME)
    lidar_root, lidar_to_root = to_root(config.LIDAR_FRAME)
    if array_root != lidar_root:
        raise ValueError(f"No /tf_static chain links '{config.LIDAR_FRAME}' and '{config.ARRAY_FRAME}'. "
                         "Check the frame names in config.py.")
    return np.linalg.inv(array_to_root) @ lidar_to_root


def scan_in_array_frame(scan, transform):
    #LaserScan -> ranges [B] (m, NaN = no return), angles [B] (rad), both in the array frame
    r = np.asarray(scan.ranges, dtype=np.float64)
    a = scan.angle_min + scan.angle_increment * np.arange(len(r))
    r[~np.isfinite(r) | (r < scan.range_min) | (r > scan.range_max)] = np.nan
    points = transform @ np.stack([r * np.cos(a), r * np.sin(a), np.ones_like(r)])  #(3, B)
    return np.hypot(points[0], points[1]), np.arctan2(points[1], points[0])


def nearest_index(times, queries):
    #Index of the nearest entry in sorted `times` for each query time
    right = np.clip(np.searchsorted(times, queries), 1, len(times) - 1)
    left = right - 1
    return np.where(queries - times[left] <= times[right] - queries, left, right)


def convert(bag_dir, location, temperature_c):
    typestore = get_typestore(Stores.ROS2_JAZZY)  #distribution in the repo Dockerfile
    pings, scans, odom, transforms = [], [], [], []
    with Reader(bag_dir) as reader:
        topics = {config.PING_TOPIC, config.SCAN_TOPIC, config.ODOM_TOPIC, config.TF_STATIC_TOPIC}
        connections = [c for c in reader.connections if c.topic in topics]
        #EchoPing is our own message: register it under the type name the recorder used
        for msgtype in {c.msgtype for c in connections if c.topic == config.PING_TOPIC}:
            typestore.register(get_types_from_msg(config.ECHO_PING_MSG_DEFINITION, msgtype))
        for connection, _, raw in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(raw, connection.msgtype)
            if connection.topic == config.PING_TOPIC:
                pings.append(msg)
            elif connection.topic == config.SCAN_TOPIC:
                scans.append(msg)
            elif connection.topic == config.ODOM_TOPIC:
                p = msg.pose.pose
                odom.append((stamp_s(msg.header), p.position.x, p.position.y, yaw_of(p.orientation)))
            else:
                transforms += msg.transforms
    #shortcut: whole bag in memory, about 1.6 GB audio per 10 min. Write in chunks if bags get longer.

    if not pings or not scans or not odom:
        print(f"{bag_dir}: skipped, {len(pings)} pings, {len(scans)} scans, {len(odom)} odometry messages")
        return
    shape = (config.N_MICS, config.N_SAMPLES_PER_PING)
    good = [p for p in pings if (p.n_channels, p.n_samples) == shape]
    if len(good) < len(pings):
        print(f"{bag_dir}: dropped {len(pings) - len(good)} pings that are not {shape[0]} x {shape[1]} samples")
    pings = sorted(good, key=lambda p: stamp_s(p.header))
    t_chirp = np.array([stamp_s(p.header) for p in pings])

    scans = sorted(scans, key=lambda s: stamp_s(s.header))
    scan_times = np.array([stamp_s(s.header) for s in scans])
    pair = nearest_index(scan_times, t_chirp)
    keep = np.abs(scan_times[pair] - t_chirp) <= config.MAX_PAIR_GAP_S
    print(f"{bag_dir}: {keep.sum()} of {len(pings)} pings have a scan within {config.MAX_PAIR_GAP_S} s")
    if not keep.any():
        return

    transform = lidar_to_array(transforms)
    converted = [scan_in_array_frame(scans[j], transform) for j in pair[keep]]
    n_beams = max(len(r) for r, _ in converted)  #beam count can vary per scan: pad with NaN
    lidar_ranges = np.full((len(converted), n_beams), np.nan, dtype=np.float32)
    lidar_angles = np.full((len(converted), n_beams), np.nan, dtype=np.float32)
    for i, (r, a) in enumerate(converted):
        lidar_ranges[i, :len(r)], lidar_angles[i, :len(a)] = r, a

    odom = np.array(sorted(odom))  #(M, 4): time, x, y, yaw
    pose = odom[nearest_index(odom[:, 0], t_chirp[keep]), 1:]

    kept = [p for p, k in zip(pings, keep) if k]
    session = os.path.basename(os.path.normpath(bag_dir))
    os.makedirs(config.SESSION_DIR, exist_ok=True)
    path = os.path.join(config.SESSION_DIR, f"{session}.h5")
    with h5py.File(path, "w") as f:
        f["audio"] = np.stack([np.asarray(p.data, dtype=np.int16).reshape(shape) for p in kept])
        f["t_chirp"] = t_chirp[keep]
        f["mic_offsets"] = np.stack([np.asarray(p.mic_offsets, dtype=np.float32) for p in kept])
        f["lidar_ranges"] = lidar_ranges
        f["lidar_angles"] = lidar_angles
        f["pose"] = pose.astype(np.float32)
        f.attrs["location"] = location or session
        f.attrs["session"] = session
        f.attrs["temperature_c"] = temperature_c
        f.attrs["sample_rate_hz"] = kept[0].sample_rate
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Step 1: convert ROS 2 bags to session files.")
    parser.add_argument("bags", nargs="*", help="bag folders (default: every bag in config.RAW_BAG_DIR)")
    parser.add_argument("--location", help="location name for all given bags (default: the bag folder name)")
    parser.add_argument("--temperature-c", type=float, default=float("nan"), help="air temperature, deg C")
    args = parser.parse_args()

    #A ROS 2 bag is a folder with a metadata.yaml in it
    bags = args.bags or sorted(os.path.dirname(p) for p in glob.glob(os.path.join(config.RAW_BAG_DIR, "*", "metadata.yaml")))
    if not bags:
        raise SystemExit(f"No bags found in {config.RAW_BAG_DIR}")
    for bag_dir in bags:
        convert(bag_dir, args.location, args.temperature_c)


if __name__ == "__main__":
    main()
