#Step 2: session files (SESSION_DIR) -> processed files (PROCESSED_DIR/<session>.h5).
#Image from echo_core, the same front-end the robot uses. Target and mask from the LiDAR.
#Sessions are independent, so --workers processes each take one (processes, not threads: Python runs one thread at a time).
#--skip-done skips sessions already processed, to continue after a time limit; delete a half-written file first.
#--augment K also writes <session>_aug<k>.h5 for training sessions: the raw audio changed before beamforming.
#Known label noise: the LiDAR sees one plane, sound also reflects off things above and below it.
import argparse
import glob
import multiprocessing
import os
import sys
import zlib

import h5py
import numpy as np
from echo_core.frontend import ping_to_image, session_templates

import config
from echo_ml import data

N_WORKERS = max(1, (os.cpu_count() or 2) // 2)  #one per physical core, hyper-threads add little to numpy work


def augment_ping(audio, direct, temperature_c, rng):
    #Raw-audio augmentation before beamforming: per-mic gain, maybe one mic lost, sync jitter, temperature error
    audio = audio * np.exp(config.AUGMENT_MIC_GAIN_STD * rng.standard_normal(config.N_MICS))[:, None]
    if rng.random() < config.AUGMENT_MIC_DROP_P:
        audio[rng.integers(config.N_MICS)] = 0
    direct = direct + rng.integers(-config.AUGMENT_SYNC_SAMPLES, config.AUGMENT_SYNC_SAMPLES + 1, config.N_MICS)
    return audio, direct, temperature_c + config.AUGMENT_TEMPERATURE_STD_C * rng.standard_normal()


def out_name(path, copy):
    #copy 0 = the real session, 1..K = augmented copies (data.EchoDataset uses those for training only)
    name = os.path.splitext(os.path.basename(path))[0] + (f"_aug{copy}" if copy else "")
    return os.path.join(config.PROCESSED_DIR, name + ".h5")


def process(job):
    path, copy = job
    rng = np.random.default_rng([copy, zlib.crc32(path.encode())])  #same copy, same changes
    with h5py.File(path, "r") as f:
        temperature_c = float(f.attrs["temperature_c"])
        if np.isnan(temperature_c):
            temperature_c = config.ASSUMED_TEMPERATURE_C
        n_pings = len(f["t_chirp"])
        templates, direct, on_line = session_templates(f["audio"])  #per-mic direct chirps and session-wide sync
        image = np.empty((n_pings, config.N_DIRECTIONS, config.N_RANGE_BINS), dtype=np.float16)
        for i in range(n_pings):  #one ping at a time, a whole session's audio never sits in memory
            args = (f["audio"][i], direct[i], temperature_c)
            if copy:
                args = augment_ping(*args, rng)
            image[i] = ping_to_image(args[0], args[2], templates, args[1])
        target_bin, mask = data.make_targets(f["lidar_ranges"][:], f["lidar_angles"][:])
        location, session = f.attrs["location"], f.attrs["session"]
    #ponytail: no recorded-noise augmentation, add it here once there are noise-only recordings of the robot
    out = out_name(path, copy)
    data.write_processed(out, image, target_bin, mask, location, session)
    return (f"{path}: direct chirp on the session line, % of pings per mic: {np.round(on_line).astype(int)}\n"
            f"{out}: {n_pings} pings, location {location}")


def main():
    parser = argparse.ArgumentParser(description="Step 2: session files -> processed files.")
    parser.add_argument("--workers", type=int, default=N_WORKERS, help="sessions processed at the same time, one CPU core each")
    parser.add_argument("--skip-done", action="store_true", help="skip sessions that already have a processed file")
    parser.add_argument("--augment", type=int, default=0, metavar="K", help="also K raw-audio augmented copies of each training session")
    args = parser.parse_args()
    sessions = sorted(glob.glob(os.path.join(config.SESSION_DIR, "*.h5")))
    if not sessions:
        sys.exit(f"No session files in {config.SESSION_DIR}. Run 1_convert_bags.py first.")
    jobs = [(p, 0) for p in sessions]
    for p in sessions:
        with h5py.File(p, "r") as f:
            if f.attrs["location"] in config.TRAIN_LOCATIONS:
                jobs += [(p, k) for k in range(1, args.augment + 1)]
    if args.skip_done:
        jobs = [j for j in jobs if not os.path.exists(out_name(*j))]
    print(f"{len(jobs)} files to make, {args.workers} worker processes", flush=True)
    with multiprocessing.Pool(args.workers) as pool:
        for n, message in enumerate(pool.imap_unordered(process, jobs), 1):  #finished order, not file order
            print(f"[{n}/{len(jobs)}] {message}", flush=True)


if __name__ == "__main__":
    main()
