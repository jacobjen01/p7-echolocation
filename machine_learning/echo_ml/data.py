#Targets, the processed file format and data loading (steps 2, 3, 4).
#Processed file, N pings: image float16 [N, 64, 512], target_bin int16 [N, 64]
#(0-511, or 512 = nothing), mask bool [N, 64]. Attrs: location, session, grid settings.
import functools
import glob
import os

import h5py
import numpy as np
import torch
from echo_core.frontend import motion_compensate

import config

#Grid settings stored in every processed file and the export JSON
GRID_NAMES = [
    "N_DIRECTIONS", "DIRECTION_MIN_DEG", "DIRECTION_STEP_DEG", "BEAMS_PER_ROW", "FACING_DEG",
    "N_RANGE_BINS", "RANGE_MIN_M", "RANGE_MAX_M",
    "SAMPLE_RATE_HZ", "N_MICS", "PING_WINDOW_S", "NOTHING_CLASS",
]
DIRECTIONS_DEG = config.DIRECTION_MIN_DEG + config.DIRECTION_STEP_DEG * np.arange(config.N_DIRECTIONS)  #(64,) bin centres, + = left
RANGES_M = config.RANGE_MIN_M + config.RANGE_BIN_M * (np.arange(config.N_RANGE_BINS) + 0.5)  #(512,) bin centres


def make_targets(ranges_m, angles_rad):
    #LiDAR beams [N, B] (m, rad, array frame; NaN range = no return, NaN angle too = padding)
    #-> target_bin int16 [N, 64], mask bool [N, 64].
    #Target = nearest return inside each direction bin; none within RANGE_MAX_M = NOTHING_CLASS.
    #Masked when most beams of the bin got no return: the LiDAR could not look there (speaker poles, glass),
    #so "nothing" would be a wrong label. The S3 reaches ~40 m, an empty room always returns.
    ranges_m = np.asarray(ranges_m, dtype=np.float64)
    angles_deg = np.degrees(np.asarray(angles_rad, dtype=np.float64))
    n_pings = ranges_m.shape[0]

    lower_edge = config.DIRECTION_MIN_DEG - config.DIRECTION_STEP_DEG / 2  #bin = centre +- half a step
    with np.errstate(invalid="ignore"):  #NaN angles are dropped below
        direction = np.floor((angles_deg - lower_edge) % 360 / config.DIRECTION_STEP_DEG)  #% 360: +178 deg is the -180 bin
    beam = (direction >= 0) & (direction < config.N_DIRECTIONS)  #False for padding (NaN angle)
    usable = beam & np.isfinite(ranges_m)

    nearest = np.full((n_pings, config.N_DIRECTIONS), np.inf)  #inf = no return in this bin
    ping = np.broadcast_to(np.arange(n_pings)[:, None], ranges_m.shape)
    np.minimum.at(nearest, (ping[usable], direction[usable].astype(int)), ranges_m[usable])
    beams, empty = np.zeros((2, n_pings, config.N_DIRECTIONS))
    np.add.at(beams, (ping[beam], direction[beam].astype(int)), 1)
    np.add.at(empty, (ping[beam & ~usable], direction[beam & ~usable].astype(int)), 1)

    in_range = (nearest >= config.RANGE_MIN_M) & (nearest < config.RANGE_MAX_M)
    with np.errstate(invalid="ignore"):  #inf values are replaced below
        bins = np.floor((nearest - config.RANGE_MIN_M) / config.RANGE_BIN_M)
    target_bin = np.where(in_range, bins, config.NOTHING_CLASS).astype(np.int16)

    in_sector = np.abs(DIRECTIONS_DEG) <= config.SECTOR_HALF_WIDTH_DEG  #(64,)
    mask = in_sector[None, :] & ~(nearest < config.BLOCKED_M)  #robot parts / blocked view, and the direct chirp hides it anyway
    mask &= ~(empty > config.BLIND_FRACTION * beams)  #LiDAR blind here
    return target_bin, mask


def session_poses(session, n_pings):
    #Odometry pose per ping from the step 1 session file -> (n, 3); NaN when the file or /odom is missing
    path = os.path.join(config.SESSION_DIR, f"{session}.h5")
    if not os.path.exists(path):
        return np.full((n_pings, 3), np.nan, np.float32)
    with h5py.File(path, "r") as f:
        pose = f["pose"][:]
    return pose if len(pose) == n_pings else np.full((n_pings, 3), np.nan, np.float32)


def session_incidence(session, n_pings):
    #Wall incidence angle per ping and direction, deg, from make_incidence.py -> float16 (n, 64); all 0 if missing.
    #Corners, clutter and no fit are stored as 0: they count as square-on
    path = os.path.join(config.INCIDENCE_DIR, f"{session}.npy")
    return np.load(path) if os.path.exists(path) else np.zeros((n_pings, config.N_DIRECTIONS), np.float16)


def write_processed(path, image, target_bin, mask, location, session):
    #Write one processed file. Images as float16 to halve the size.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        f["image"] = np.asarray(image, dtype=np.float16)
        f["target_bin"] = np.asarray(target_bin, dtype=np.int16)
        f["mask"] = np.asarray(mask, dtype=bool)
        f.attrs["location"] = location
        f.attrs["session"] = session
        for name in GRID_NAMES:
            f.attrs[name] = getattr(config, name)


class EchoDataset(torch.utils.data.Dataset):
    #All processed pings from the given locations. Labels in memory; images (about 64 kB per ping) stay on disk,
    #memory-mapped: the OS caches them once for all GPU processes, so a big dataset need not fit in each one.
    #A DataLoader groups the pings into batches. augment=True for training only.

    def __init__(self, locations, augment=False):
        use_incidence = config.SLANT_WEIGHT != 1.0 or config.NOTHING_ABOVE_DEG > 0
        parts, targets, masks, names, sessions, poses, incidences = [], [], [], [], [], [], []
        for path in sorted(glob.glob(os.path.join(config.PROCESSED_DIR, "*.h5"))):
            if "_aug" in os.path.basename(path) and not augment:
                continue  #raw-audio copies from step 2 --augment: training only, never val or test
            with h5py.File(path, "r") as f:
                if f.attrs["location"] not in locations:
                    continue
                stale = [name for name in GRID_NAMES if f.attrs[name] != getattr(config, name)]
                if stale:
                    raise ValueError(f"{path} was made with a different {', '.join(stale)} than echo_core/config.py. "
                                     "Run step 2 again or set another PROCESSED_VERSION.")
                offset = f["image"].id.get_offset()  #None if chunked or compressed: write_processed never does that
                if offset is None:
                    raise ValueError(f"{path}: image is not stored contiguously, run step 2 again")
                parts.append(np.memmap(path, dtype=f["image"].dtype, mode="r", offset=offset, shape=f["image"].shape))
                targets.append(f["target_bin"][:])
                masks.append(f["mask"][:])
                poses.append(session_poses(f.attrs["session"], len(targets[-1])))
                incidences.append(session_incidence(f.attrs["session"], len(targets[-1])) if use_incidence else None)
                names += [f.attrs["location"]] * len(targets[-1])
                sessions += [f.attrs["session"]] * len(targets[-1])
        if not parts:
            raise FileNotFoundError(f"No processed files for {locations} in {config.PROCESSED_DIR}. "
                                    "Run 2_make_dataset.py first, and check the location names in config.py.")
        self.parts = parts  #one memory-mapped (n, 64, 512) float16 array per session file
        lengths = [len(t) for t in targets]
        self.part = np.repeat(np.arange(len(parts)), lengths)  #(N,) file of each ping
        self.local = np.arange(sum(lengths)) - np.repeat(np.cumsum([0] + lengths[:-1]), lengths)  #(N,) ping in its file
        self.target_bin = np.concatenate(targets).astype(np.int64)  #(N, 64)
        self.mask = np.concatenate(masks)  #(N, 64)
        self.locations = np.array(names)  #(N,)
        self.sessions = np.array(sessions)  #(N,), session file name of each ping
        self.poses = np.concatenate(poses)  #(N, 3) odom x, y, yaw; NaN without /odom
        self.augment = augment
        self.incidence = np.concatenate(incidences) if use_incidence else None  #(N, 64) wall incidence, deg
        #Previous ping in the same session; the first ping of a session repeats itself.
        #shortcut: ignores dropped pings, so a gap can make "previous" a few 100 ms older.
        starts = np.cumsum([0] + [len(t) for t in targets[:-1]])
        self.previous = np.arange(len(self.target_bin)) - 1
        self.previous[starts] = starts

    @functools.cached_property
    def images(self):
        #All images in RAM, (N, 64, 512) float16. For evaluation and the baseline on small sets, not for training.
        return np.concatenate(self.parts)

    def __len__(self):
        return len(self.target_bin)

    def __getitem__(self, i):
        #-> image float32 [N_PINGS_STACKED, 64, 512] (this ping first, then older ones),
        #target_bin int64 [64], mask bool [64]. Targets are for this ping.
        pings = [i]
        for _ in range(config.N_PINGS_STACKED - 1):
            pings.append(self.previous[pings[-1]])
        image = self.parts[self.part[i]][self.local[pings]].astype(np.float32)  #stacked pings share a session
        if config.MOTION == 1:
            image = motion_compensate(image, self.poses[pings])
        elif config.MOTION == 2:
            image = np.concatenate([image, motion_compensate(image, self.poses[pings])[1:]])  #raw stack + moved older pings
        image = torch.from_numpy(image)
        target_bin, mask = torch.from_numpy(self.target_bin[i]), torch.from_numpy(self.mask[i])
        if self.augment and self.incidence is not None:  #training only: val and test stay scored against the LiDAR
            incidence = torch.from_numpy(self.incidence[i].astype(np.float32))
            if config.NOTHING_ABOVE_DEG > 0:  #wall mirrors the chirp away: "nothing" is what the net can hear
                target_bin = torch.where(incidence > config.NOTHING_ABOVE_DEG, config.NOTHING_CLASS, target_bin)
            if config.SLANT_WEIGHT != 1.0:
                #training loss weight instead of the bool mask: slanted walls count less (masked_soft_cross_entropy takes floats)
                mask = mask.float() * torch.where(incidence > config.SLANT_DEG, config.SLANT_WEIGHT, 1.0)
        if self.augment:
            #Image-level only. Raw-audio augmentation belongs in step 2.
            image = image + config.AUGMENT_GAIN_STD * torch.randn(())  #gain change
            image = image + config.AUGMENT_NOISE_STD * torch.randn_like(image)  #pixel noise
            #Turn the robot: the image covers 360 deg, so rolling the rows is a new heading in the same room.
            #ponytail: ignores that the mic ring and robot body are not fully symmetric
            k = int(torch.randint(config.N_DIRECTIONS, ()))
            image, target_bin, mask = image.roll(k, dims=1), target_bin.roll(k), mask.roll(k)
        return image, target_bin, mask
