"""
Shared code for the audio services of multi_recorder and replay_recorder.

A "mic" here is any object with mic_id, serial, sample_rate and buffer
(an AudioBuffer), so the real recorder and the replay node answer GetAudio
in exactly the same way.
"""

import array

from builtin_interfaces.msg import Time
from p7_interfaces.msg import MicRecording


def chunk_to_msg(mic, chunk) -> MicRecording:
    msg = MicRecording()
    msg.mic_id = mic.mic_id
    msg.serial = mic.serial
    msg.sample_rate = mic.sample_rate
    msg.first_sample_index = chunk.first_sample_index
    msg.stamp = Time(sec=chunk.stamp_ns // 1_000_000_000, nanosec=chunk.stamp_ns % 1_000_000_000)
    msg.gap = chunk.gap
    msg.newest_sample_index = chunk.newest_sample_index
    # array.array from raw bytes is a plain memory copy. Assigning a numpy
    # array directly makes rclpy check every sample one by one (~300x slower).
    msg.data = array.array('h', chunk.data.tobytes())
    return msg


def handle_get_audio(request, response, mics, default_max_samples: int):
    """Fill a GetAudio response: new data since each requested cursor."""
    by_id = {m.mic_id: m for m in mics}
    ids = list(request.mic_ids) or [m.mic_id for m in mics]
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        response.success = False
        response.message = f'unknown mic id(s) {unknown}; available: {list(by_id)}'
        return response
    cursors = list(request.from_sample_index)
    if cursors and len(cursors) != len(ids):
        response.success = False
        response.message = (f'from_sample_index has {len(cursors)} entries, '
                            f'but {len(ids)} mics were requested')
        return response
    cursors = cursors or [0] * len(ids)
    max_samples = request.max_samples or default_max_samples
    for mic_id, cursor in zip(ids, cursors):
        mic = by_id[mic_id]
        response.chunks.append(chunk_to_msg(mic, mic.buffer.read(cursor, max_samples)))
    response.success = True
    response.message = ''
    return response
