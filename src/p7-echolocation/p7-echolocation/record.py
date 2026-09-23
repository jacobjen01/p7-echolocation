import rclpy
from rclpy.node import Node
import sounddevice as sd
import numpy as np

class Recorder(Node):
    def __init__(self):
        super().__init__('Recorder')
        self.record_pub = self.create_publisher(datatype, 'recording', 10)

        self.SAMPLE_RATE = 384000
        self.CHANNELS = 1
        self.BLOCK_SIZE = 4096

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

    self.record_pub.publish(samples)

with sd.InputStream(
    samplerate=self.SAMPLE_RATE,
    channels=self.CHANNELS,
    dtype="int16",
    blocksize=self.BLOCK_SIZE,
    device="hw:1,0",
    callback=callback,
):
    print("Streaming AudioMoth...")
    input("Press Enter to stop\n")
