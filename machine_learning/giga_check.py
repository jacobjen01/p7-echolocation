#One-off gate before training: is the 10 Hz chirp really in each bag's audio? Prints "GOOD <bag>" or "BAD <bag>".
#Run from machine_learning/ in the container: python giga_check.py <bag dir>...
import importlib
import sys
from pathlib import Path

import numpy as np
from echo_core.frontend import matched_filter
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

import config

step1 = importlib.import_module("1_convert_bags")
FS = config.SAMPLE_RATE_HZ
PER = FS // 10
for bag in sys.argv[1:]:
    typestore, blocks = get_typestore(Stores.ROS2_JAZZY), []
    with Reader(Path(bag)) as reader:
        conns = [c for c in reader.connections if c.topic == config.AUDIO_TOPIC]
        for c in conns:
            if c.msgtype not in typestore.fielddefs:
                typestore.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        for c, _, raw in reader.messages(connections=conns):
            m = typestore.deserialize_cdr(raw, c.msgtype)
            blocks.append((np.array([r.first_sample for r in m.recordings], dtype=np.int64), np.stack([r.data for r in m.recordings])))
    audio = step1.stitch(blocks)
    env = np.concatenate([np.abs(matched_filter(audio[:, s:s + FS + 4000].astype(np.float64)))[:, :FS].sum(0)
                          for s in range(0, audio.shape[1] - FS, FS)])
    med = np.median(env)
    contrast = [20 * np.log10(np.median(env[s * FS:(s + 30) * FS][:300 * PER].reshape(300, PER), 0).max() / med)
                for s in range(0, len(env) // FS - 29, 30)]
    good = len(contrast) and np.mean(np.array(contrast) > 15) >= 0.8
    print(f"{'GOOD' if good else 'BAD'} {bag} {len(env) / FS:.0f} s, steady chirp per 30 s: {np.round(contrast, 1)}", flush=True)
