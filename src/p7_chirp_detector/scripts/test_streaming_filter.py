"""Check that block-wise filtering with memory gives the same result as filtering all at once."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from p7_chirp_detector.detector import apply_bandpass, design_bandpass

BLOCK_SIZE = 4096
plt.rcParams["agg.path.chunksize"] = 10000

sample_rate, audio_data = wavfile.read("recordings/data/quiet_1s.wav")
x = audio_data[:3 * sample_rate]                     # first 3 s, raw
sos = design_bandpass(sample_rate, 20000, 70000, order=4)

# A: the whole signal at once
a, _ = apply_bandpass(sos, x)

# B: blocks of 4096, carrying the filter memory from block to block
blocks_b = []
zi = None
for start in range(0, len(x), BLOCK_SIZE):
    y, zi = apply_bandpass(sos, x[start:start + BLOCK_SIZE], zi)
    blocks_b.append(y)
b = np.concatenate(blocks_b)

# C: blocks of 4096, but the memory starts empty for every block
blocks_c = []
for start in range(0, len(x), BLOCK_SIZE):
    y, _ = apply_bandpass(sos, x[start:start + BLOCK_SIZE])
    blocks_c.append(y)
c = np.concatenate(blocks_c)

print(f"A vs B: allclose={np.allclose(a, b)}, max difference={np.max(np.abs(a - b)):.3g}")
print(f"A vs C: allclose={np.allclose(a, c)}, max difference={np.max(np.abs(a - c)):.3g}")

time = np.arange(len(x)) / sample_rate
plt.plot(time, a - c)
plt.title("A − C: errors at the block borders (no filter memory)")
plt.xlabel("Time [s]")
plt.ylabel("Difference")
plt.grid()
plt.show()