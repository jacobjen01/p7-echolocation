import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import welch

plt.rcParams["agg.path.chunksize"] = 10000

FOLDER = "/home/artem/ros_bag/standing_still_3_4"
N_MICS = 7
START_S = 0.0       # start of the plotted window [s]
DURATION_S = 0.32    # length of the plotted window [s] (0.1 s = one ping at 10 Hz)
NPERSEG = 8192      # Welch segment length -> resolution fs/NPERSEG ≈ 47 Hz
NOTCH_HZ = 44_500   # known steady tone, marked in the spectrum
BAND_HZ = (20_000, 70_000)

fig, axes = plt.subplots(N_MICS, 1, figsize=(12, 14), sharex=True, sharey=True)
fig_f, axes_f = plt.subplots(N_MICS, 1, figsize=(12, 14), sharex=True, sharey=True)

print(f"{'mic':<6}{'peak':>8}{'RMS':>10}{'peak dBFS':>11}{'clipped':>9}")
for i in range(N_MICS):
    path = os.path.join(FOLDER, f"mic_mic{i}.wav")
    if not os.path.exists(path):
        print(f"mic{i}: file not found ({path})")
        axes[i].set_ylabel(f"mic{i}\n(missing)")
        continue

    fs, x = wavfile.read(path)
    if x.ndim > 1:                      # keep first channel if not mono
        x = x[:, 0]
    clipped = int(np.sum((x >= 32767) | (x <= -32768)))
    x = x.astype(np.float64)            # float before squaring (int16 overflows)
    x = x - np.mean(x)                  # remove DC so RMS is fair

    # Statistics over the whole file
    peak = np.max(np.abs(x))
    rms = np.sqrt(np.mean(x ** 2))
    peak_dbfs = 20 * np.log10(peak / 32768 + 1e-12)
    print(f"mic{i:<3}{peak:>8.0f}{rms:>10.1f}{peak_dbfs:>11.1f}{clipped:>9d}")

    # Spectrum of the whole file (Welch = averaged FFTs, smoother than one FFT)
    f, psd = welch(x, fs=fs, nperseg=NPERSEG)
    ax = axes_f[i]
    ax.plot(f / 1000, 10 * np.log10(psd + 1e-20), linewidth=0.8)
    ax.axvspan(BAND_HZ[0] / 1000, BAND_HZ[1] / 1000, color="green", alpha=0.08)
    ax.axvline(NOTCH_HZ / 1000, color="red", linestyle="--", linewidth=0.8)
    ax.set_ylabel(f"mic{i}\n[dB]")
    ax.grid(True)

    # Plot only a window (plotting the whole file is very slow)
    a = int(START_S * fs)
    b = a + int(DURATION_S * fs)
    seg = x[a:b]
    t = START_S + np.arange(len(seg)) / fs
    axes[i].plot(t, seg, linewidth=0.5)
    axes[i].set_ylabel(f"mic{i}")
    axes[i].grid(True)

axes[-1].set_xlabel("Time [s]")
fig.suptitle("All mics, same amplitude scale")
fig.tight_layout()

axes_f[-1].set_xlim(0, 192)
axes_f[-1].set_xlabel("Frequency [kHz]")
fig_f.suptitle("Spectrum per mic (Welch, whole file) — green: 20–70 kHz band, red: 44.5 kHz tone")
fig_f.tight_layout()

plt.show()