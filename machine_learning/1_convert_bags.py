#Step 1: ROS 2 bags (RAW_BAG_DIR, one folder each) -> one session file per bag, SESSION_DIR/<bag>.h5.
#The recorder streams all mics continuously, so pings are cut out where the direct chirp is.
#Session file, N pings: audio int16 [N, 7, 19200], t_chirp float64 [N] (s, ROS time),
#lidar_ranges / lidar_angles float32 [N, B] (m / rad, array frame; NaN range = no return, NaN angle too = padding), pose float32 [N, 3]
#(x m, y m, yaw rad, NaN without /odom). Without /scan the LiDAR is all NaN: fine for checks, not for training.
#Attrs: location, session, temperature_c (NaN if unknown), sample_rate_hz, created.
#Raw audio is kept, so echo_core can change later without re-recording.
import argparse
import datetime
import glob
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
from echo_core.frontend import TEMPLATE, matched_filter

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
        print(f"No /tf_static chain links '{config.LIDAR_FRAME}' and '{config.ARRAY_FRAME}', using LIDAR_POSE_IN_ARRAY")
        return pose_matrix(*config.LIDAR_POSE_IN_ARRAY)
    return np.linalg.inv(array_to_root) @ lidar_to_root


def scan_in_array_frame(scan, transform):
    #LaserScan -> ranges [B] (m, NaN = no return), angles [B] (rad), both in the array frame.
    #No-return beams keep their angle: step 2 masks directions the LiDAR could not see into.
    r = np.asarray(scan.ranges, dtype=np.float64)
    a = scan.angle_min + scan.angle_increment * np.arange(len(r))
    r[~np.isfinite(r) | (r < scan.range_min) | (r > scan.range_max)] = np.nan
    d = np.where(np.isnan(r), 10.0, r)  #no return: a point 10 m out gives the direction, the 4 mm LiDAR offset vanishes there
    points = transform @ np.stack([d * np.cos(a), d * np.sin(a), np.ones_like(d)])  #(3, B)
    return np.where(np.isnan(r), np.nan, np.hypot(points[0], points[1])), np.arctan2(points[1], points[0])


def nearest_index(times, queries):
    #Index of the nearest entry in sorted `times` for each query time
    right = np.clip(np.searchsorted(times, queries), 1, len(times) - 1)
    left = right - 1
    return np.where(queries - times[left] <= times[right] - queries, left, right)


def stitch(blocks):
    #[(first_sample [7], data [7, n])] -> audio int16 [7, T], each block placed at its own first_sample.
    #Dropped rounds stay zero. Lost USB packets inside a block are invisible, ping_to_image syncs each ping.
    start = blocks[0][0]
    length = max(f.max() - start.min() + d.shape[1] for f, d in blocks)
    audio = np.zeros((config.N_MICS, length), dtype=np.int16)
    for first, data in blocks:
        for mic in range(config.N_MICS):
            audio[mic, first[mic] - start[mic]:][:data.shape[1]] = data[mic]
    return audio


def not_glass(bag_dir, t_chirp):
    #<bag>.window_labels_per_second.json next to the bag lists the seconds with glass in view: the LiDAR sees through
    #glass, sound bounces off it, so those labels are wrong. -> bool per ping, False within GLASS_MARGIN_S of one.
    path = os.path.normpath(bag_dir) + ".window_labels_per_second.json"
    if not os.path.exists(path):
        return np.ones(len(t_chirp), dtype=bool)
    with open(path) as f:
        glass = np.array(json.load(f)["window_snapshot_times_ns"], dtype=np.float64) / 1e9
    if not len(glass):
        return np.ones(len(t_chirp), dtype=bool)
    return np.abs(t_chirp[:, None] - glass[None]).min(axis=1) > config.GLASS_MARGIN_S


def find_chirps(audio):
    #Sample index of each direct chirp. Envelope = matched filter summed over the mics.
    #Far-wall echoes can beat the threshold just before a chirp, so chirps are fitted to the steady chirp timer.
    step = config.SAMPLE_RATE_HZ  #1 s chunks keep the FFT small
    envelope = np.concatenate([
        np.abs(matched_filter(audio[:, s:s + step + len(TEMPLATE)].astype(np.float64)))[:, :step].sum(axis=0).astype(np.float32)
        for s in range(0, audio.shape[1], step)])
    threshold = np.median(envelope) * 10 ** (config.CHIRP_DETECT_DB / 20)
    #Chirp period: strongest repeat of the envelope (0.25 ms bins), between one ping window and 2 s
    bin_ = 96
    x = envelope[:len(envelope) // bin_ * bin_].reshape(-1, bin_).max(axis=1)
    repeat = np.fft.irfft(np.abs(np.fft.rfft(x - x.mean(), 2 * len(x))) ** 2)[:len(x)]
    lo, hi = config.N_SAMPLES_PER_PING // bin_, 2 * config.SAMPLE_RATE_HZ // bin_
    if len(x) <= hi:
        return np.array([], dtype=int)  #shortcut: needs more than 2 s of audio
    first = lo + np.argmax(repeat[lo:hi] >= 0.7 * repeat[lo:hi].max())  #shortest strong repeat, not a multiple of it
    period = bin_ * (first + np.argmax(repeat[first:first + 20]))  #top of that repeat peak, within 5 ms
    #Rough chirps: loudest peak per period. Mostly direct chirps, the fit below drops the echoes.
    rough = np.array([s + np.argmax(envelope[s:s + period]) for s in range(0, len(envelope) - period, period)])
    w = round(config.CHIRP_JITTER_S * config.SAMPLE_RATE_HZ)
    offset = (rough[:, None] - rough[None]) % period  #ponytail: n^2, fine for bags of minutes
    start = rough[np.argmax(((offset < w) | (offset > period - w)).sum(axis=1))]  #in step with the most others
    for _ in range(20):  #fit chirp = start + k * period, growing out from the start as the period sharpens
        k = np.round((rough - start) / period)
        on_line = np.abs(rough - start - k * period) < w
        period, start = np.polyfit(k[on_line], rough[on_line], 1)
    chirps = []
    for k in range(int(np.ceil((w - start) / period)), int((len(envelope) - w - start) // period) + 1):
        t = round(start + k * period)
        window = envelope[t - w:t + w]
        if window.max() > threshold:  #no chirp here: dropped audio
            #chirp start: first rise above a quarter of the local peak, so a loud near echo after it is not taken
            chirps.append(t - w + int(np.argmax(window > window.max() / 4)))
    return np.array(chirps, dtype=int)


def convert(bag_dir, location):
    blocks, block_times, temperatures, scans, odom, transforms = [], [], [], [], [], []
    typestore = get_typestore(Stores.ROS2_JAZZY)  #distribution in the repo Dockerfile
    with Reader(Path(bag_dir)) as reader:
        topics = {config.AUDIO_TOPIC, config.TEMPERATURE_TOPIC, config.SCAN_TOPIC, config.ODOM_TOPIC, config.TF_STATIC_TOPIC}
        connections = [c for c in reader.connections if c.topic in topics]
        #Own messages (MicRecordings): definition from the bag. Only used topics, other drivers' definitions can be broken.
        for c in connections:
            if c.msgtype not in typestore.fielddefs:
                typestore.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        for connection, _, raw in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(raw, connection.msgtype)
            if connection.topic == config.AUDIO_TOPIC:
                if [r.mic_id for r in msg.recordings] != config.MIC_IDS:
                    raise ValueError(f"{bag_dir}: mics {[r.mic_id for r in msg.recordings]}, expected {config.MIC_IDS}")
                blocks.append((np.array([r.first_sample for r in msg.recordings], dtype=np.int64), np.stack([r.data for r in msg.recordings])))
                block_times.append(stamp_s(msg.header))
            elif connection.topic == config.TEMPERATURE_TOPIC:
                temperatures.append(msg.temperature)
            elif connection.topic == config.SCAN_TOPIC:
                scans.append(msg)
            elif connection.topic == config.ODOM_TOPIC:
                p = msg.pose.pose
                odom.append((stamp_s(msg.header), p.position.x, p.position.y, yaw_of(p.orientation)))
            else:
                transforms += msg.transforms
    #shortcut: whole bag in memory, about 330 MB audio per minute. Process in chunks if bags get longer.

    if not blocks:
        print(f"{bag_dir}: skipped, no {config.AUDIO_TOPIC}")
        return
    audio = stitch(blocks)
    chirps = find_chirps(audio)
    before = round(config.PRE_CHIRP_S * config.SAMPLE_RATE_HZ)
    chirps = chirps[(chirps >= before) & (chirps - before + config.N_SAMPLES_PER_PING <= audio.shape[1])]
    #header stamp is taken when the block is requested, so t_chirp is good to about one block (11 ms)
    block_starts = np.array([first[0] - blocks[0][0][0] for first, _ in blocks])
    t_chirp = np.interp(chirps, block_starts, block_times)
    print(f"{bag_dir}: {audio.shape[1] / config.SAMPLE_RATE_HZ:.0f} s audio, {len(chirps)} chirps")
    if len(chirps) < 0.5 * audio.shape[1] / config.SAMPLE_RATE_HZ * 10:  #10 Hz chirps expected
        print(f"WARNING {bag_dir}: under half the expected chirps. Speaker silent (pin 33 not set after boot?) or noise")
    clear = not_glass(bag_dir, t_chirp)
    if not clear.all():
        print(f"{bag_dir}: {(~clear).sum()} of {len(chirps)} chirps dropped near glass")
        chirps, t_chirp = chirps[clear], t_chirp[clear]
    if not len(chirps):
        return

    keep = np.ones(len(chirps), dtype=bool)
    lidar_ranges = lidar_angles = np.full((len(chirps), 1), np.nan, dtype=np.float32)
    if scans:
        scans = sorted(scans, key=lambda s: stamp_s(s.header))
        scan_times = np.array([stamp_s(s.header) for s in scans])
        pair = nearest_index(scan_times, t_chirp)
        keep = np.abs(scan_times[pair] - t_chirp) <= config.MAX_PAIR_GAP_S
        print(f"{bag_dir}: {keep.sum()} of {len(chirps)} chirps have a scan within {config.MAX_PAIR_GAP_S} s")
        transform = lidar_to_array(transforms)
        converted = [scan_in_array_frame(scans[j], transform) for j in pair[keep]]
        n_beams = max((len(r) for r, _ in converted), default=1)  #beam count can vary per scan: pad with NaN
        lidar_ranges = np.full((len(converted), n_beams), np.nan, dtype=np.float32)
        lidar_angles = np.full((len(converted), n_beams), np.nan, dtype=np.float32)
        for i, (r, a) in enumerate(converted):
            lidar_ranges[i, :len(r)], lidar_angles[i, :len(a)] = r, a
    else:
        print(f"{bag_dir}: no {config.SCAN_TOPIC}, LiDAR stored as NaN")
    if not keep.any():
        return

    pose = np.full((keep.sum(), 3), np.nan)
    if odom:
        odom = np.array(sorted(odom))  #(M, 4): time, x, y, yaw
        pose = odom[nearest_index(odom[:, 0], t_chirp[keep]), 1:]

    session = os.path.basename(os.path.normpath(bag_dir))
    os.makedirs(config.SESSION_DIR, exist_ok=True)
    path = os.path.join(config.SESSION_DIR, f"{session}.h5")
    with h5py.File(path, "w") as f:
        f["audio"] = np.stack([audio[:, c - before:c - before + config.N_SAMPLES_PER_PING] for c in chirps[keep]])
        f["t_chirp"] = t_chirp[keep]
        f["lidar_ranges"] = lidar_ranges
        f["lidar_angles"] = lidar_angles
        f["pose"] = pose.astype(np.float32)
        f.attrs["location"] = location or session
        f.attrs["session"] = session
        f.attrs["temperature_c"] = np.median(temperatures) if temperatures else np.nan
        f.attrs["sample_rate_hz"] = config.SAMPLE_RATE_HZ
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Step 1: convert ROS 2 bags to session files.")
    parser.add_argument("bags", nargs="*", help="bag folders (default: every bag in config.RAW_BAG_DIR)")
    parser.add_argument("--location", help="location name for all given bags (default: the bag folder name)")
    args = parser.parse_args()

    #A ROS 2 bag is a folder with a metadata.yaml in it
    bags = args.bags or sorted(os.path.dirname(p) for p in glob.glob(os.path.join(config.RAW_BAG_DIR, "*", "metadata.yaml")))
    if not bags:
        raise SystemExit(f"No bags found in {config.RAW_BAG_DIR}")
    for bag_dir in bags:
        try:
            convert(bag_dir, args.location)
        except Exception as e:  #one broken bag must not stop the others
            print(f"{bag_dir}: skipped, {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
