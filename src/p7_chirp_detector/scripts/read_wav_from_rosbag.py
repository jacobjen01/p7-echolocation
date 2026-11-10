"""Read microphone audio from a ROS 2 bag (topic 'recordings') without ROS.

Usage:
    python3 read_wav_from_rosbag.py path/to/bag_folder

Writes one WAV file per microphone (mic_<id>.wav) into the bag folder.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

SAMPLE_RATE = 384000
TOPIC = "/recordings"                          # check the name with: ros2 bag info

MIC_RECORDING_DEF = """
string mic_id
string serial
uint64 first_sample
int16[] data
"""

MIC_RECORDINGS_DEF = """
std_msgs/Header header
MicRecording[] recordings
"""


def make_typestore():
    """Teach rosbags our custom messages, so it can decode the bytes."""
    typestore = get_typestore(Stores.ROS2_JAZZY)
    types = {}
    types.update(get_types_from_msg(MIC_RECORDING_DEF, "p7_interfaces/msg/MicRecording"))
    types.update(get_types_from_msg(MIC_RECORDINGS_DEF, "p7_interfaces/msg/MicRecordings"))
    typestore.register(types)
    return typestore


def read_chunks(bag_path):
    """Return {mic_id: [(first_sample, data), ...]} for all messages on TOPIC."""
    typestore = make_typestore()
    chunks = {}
    with Reader(Path(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == TOPIC]
        if not conns:
            topics = [c.topic for c in reader.connections]
            raise ValueError(f"Topic {TOPIC} not found. Topics in bag: {topics}")
        for conn, timestamp, raw in reader.messages(connections=conns):
            msg = typestore.deserialize_cdr(raw, conn.msgtype)
            for rec in msg.recordings:
                data = np.asarray(rec.data, dtype=np.int16)
                chunks.setdefault(rec.mic_id, []).append((int(rec.first_sample), data))
    return chunks


def build_stream(chunk_list):
    """Put each chunk at its first_sample position in one array. Missing parts stay zero."""
    chunk_list.sort(key=lambda c: c[0])
    start = chunk_list[0][0]
    end = max(fs + len(d) for fs, d in chunk_list)
    audio = np.zeros(end - start, dtype=np.int16)

    expected = start
    n_gaps, gap_samples = 0, 0
    for first_sample, data in chunk_list:
        if first_sample > expected:              # a block is missing before this one
            n_gaps += 1
            gap_samples += first_sample - expected
        i = first_sample - start
        audio[i:i + len(data)] = data
        expected = max(expected, first_sample + len(data))
    return start, audio, n_gaps, gap_samples


if __name__ == "__main__":
    bag_path = Path(sys.argv[1])
    chunks = read_chunks(bag_path)

    for mic_id, chunk_list in chunks.items():
        start, audio, n_gaps, gap_samples = build_stream(chunk_list)
        print(f"mic {mic_id}: {len(chunk_list)} messages, "
              f"{len(audio) / SAMPLE_RATE:.2f} s, first_sample={start}, "
              f"gaps={n_gaps} ({gap_samples / SAMPLE_RATE * 1000:.1f} ms missing)")
        out_file = bag_path / f"mic_{mic_id}.wav"
        wavfile.write(out_file, SAMPLE_RATE, audio)
        print(f"  saved {out_file}")