import sounddevice as sd
import numpy as np

SAMPLE_RATE = 192000 #384000
CHANNELS = 1
BLOCK_SIZE = 4096

def callback(indata, frames, time, status):
    if status:
        print(status)

    samples = indata[:, 0].copy()

    print(
        f"samples={samples.shape}, "
        f"dtype={samples.dtype}, "
        f"min={samples.min()}, "
        f"max={samples.max()}"
    )

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int16",
    blocksize=BLOCK_SIZE,
    device="hw:1,0",
    callback=callback,
):
    print("Streaming AudioMoth...")
    input("Press Enter to stop\n")