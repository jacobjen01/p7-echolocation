#Step 2: session files (SESSION_DIR) -> processed files (PROCESSED_DIR/<session>.h5).
#Image from echo_core, the same front-end the robot uses. Target and mask from the LiDAR.
#NOT TESTED on real data yet. Known label noise: the LiDAR sees one plane, sound also
#reflects off things above and below it.
import glob
import os
import sys

import h5py
import numpy as np
from echo_core.frontend import ping_to_image, session_templates

import config
from echo_ml import data


def main():
    sessions = sorted(glob.glob(os.path.join(config.SESSION_DIR, "*.h5")))
    if not sessions:
        sys.exit(f"No session files in {config.SESSION_DIR}. Run 1_convert_bags.py first.")
    for path in sessions:
        with h5py.File(path, "r") as f:
            temperature_c = float(f.attrs["temperature_c"])
            if np.isnan(temperature_c):
                temperature_c = config.ASSUMED_TEMPERATURE_C
            n_pings = len(f["t_chirp"])
            templates, direct, on_line = session_templates(f["audio"])  #per-mic direct chirps and session-wide sync
            print(f"{path}: direct chirp on the session line, % of pings per mic: {np.round(on_line).astype(int)}")
            image = np.empty((n_pings, config.N_DIRECTIONS, config.N_RANGE_BINS), dtype=np.float16)
            for i in range(n_pings):  #one ping at a time, a whole session's audio never sits in memory
                image[i] = ping_to_image(f["audio"][i], temperature_c, templates, direct[i])
            target_bin, mask = data.make_targets(f["lidar_ranges"][:], f["lidar_angles"][:])
            location, session = f.attrs["location"], f.attrs["session"]
        #shortcut: no raw-audio augmentation (drop a mic, add recorded noise, speed-of-sound jitter).
        #Add it here, before beamforming, once real data shows overfitting.
        out = os.path.join(config.PROCESSED_DIR, f"{session}.h5")
        data.write_processed(out, image, target_bin, mask, location, session)
        print(f"{out}: {n_pings} pings, location {location}")


if __name__ == "__main__":
    main()
