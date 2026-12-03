#Paper figure of the chirp: waveform, spectrogram with the two measured down-sweeps, spectrum, matched-filter output.
#Input: echo_core/chirp_template.npy (the template the pipeline uses). Run from the repo root: python recordings/plot_chirp.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal
from scipy.ndimage import median_filter

FS = 384000
SOUND_MPS = 343.0  #20 deg C
SWEEPS_MS = [(0.0, 1.65), (1.75, 4.8)]  #time gates of the two down-sweeps, ms (after 4.8 ms: ~54 kHz ring-out)
FLOOR_DB = 20  #a sweep starts and ends where its ridge is this far below its own peak
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"

x = np.load("echo_core/chirp_template.npy").astype(float)
x /= np.abs(x).max()
t_ms = np.arange(len(x)) / FS * 1e3

#Spectrogram: 0.25 ms Hann window, 10 us hop
f, ts, S = signal.stft(x, FS, window="hann", nperseg=96, noverlap=92, nfft=4096, boundary=None)
P = np.abs(S) ** 2
P_db = 10 * np.log10(P / P.max() + 1e-12)
ts_ms = ts * 1e3

def ridge(t0, t1):
    #strongest frequency per time step inside the gate, followed from the loudest point (no jumping to the other sweep)
    cols = np.flatnonzero((ts_ms >= t0) & (ts_ms <= t1))
    band = (f > 25e3) & (f < 110e3)
    start = cols[np.argmax(P[band][:, cols].max(axis=0))]
    out = {}
    for step in (1, -1):
        k, prev = start, f[band][np.argmax(P[band, start])]
        while cols[0] <= k <= cols[-1]:
            near = band & (np.abs(f - prev) < 4e3)  #a sweep moves under 4 kHz per 10 us hop
            i = np.flatnonzero(near)[np.argmax(P[near, k])]
            a, b, c = np.log(P[i - 1:i + 2, k] + 1e-30)  #parabolic peak interpolation
            prev = f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0])
            out[k] = (prev, P_db[i, k])
            k += step
    k = np.array(sorted(out))
    fr, db = np.array([out[i] for i in k]).T
    keep = db > db.max() - FLOOR_DB
    return ts_ms[k][keep], fr[keep], db[keep]

sweeps = [ridge(*g) for g in SWEEPS_MS]

#Spectrum and bands, smoothed over 1 kHz (the two sweeps interfere and make sub-kHz ripple)
F = np.abs(np.fft.rfft(x, 1 << 16)) ** 2
ff = np.fft.rfftfreq(1 << 16, 1 / FS)
F = np.convolve(F, np.ones(round(1e3 / ff[1])), "same")
F_db = 10 * np.log10(F / F.max())
peak_khz = ff[F.argmax()] / 1e3
band10 = ff[np.flatnonzero(F_db > -10)[[0, -1]]] / 1e3

#Matched filter (autocorrelation) envelope against range = delay * c / 2
ac = np.abs(signal.hilbert(np.correlate(x, x, "full")))
ac_db = 20 * np.log10(ac / ac.max())
lag_mm = (np.arange(len(ac)) - (len(x) - 1)) / FS * SOUND_MPS / 2 * 1e3
main = np.flatnonzero(ac_db > -3)
res_mm = lag_mm[main[-1]] - lag_mm[main[0]]

for n, (st, sf, _) in enumerate(sweeps, 1):
    print(f"sweep {n}: {sf[0] / 1e3:.1f} -> {sf[-1] / 1e3:.1f} kHz over {st[0]:.2f}-{st[-1]:.2f} ms")
print(f"spectrum peak {peak_khz:.1f} kHz, -10 dB band {band10[0]:.1f}-{band10[1]:.1f} kHz, "
      f"matched-filter -3 dB width {res_mm:.1f} mm of range")

#Figure: waveform over spectrogram (shared time), spectrum beside it (shared frequency), matched filter top right
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
fig = plt.figure(figsize=(7.0, 4.4), constrained_layout=True)
g = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], height_ratios=[1, 2.2])
ax_w = fig.add_subplot(g[0, 0])
ax_s = fig.add_subplot(g[1, 0], sharex=ax_w)
ax_f = fig.add_subplot(g[1, 1], sharey=ax_s)
ax_m = fig.add_subplot(g[0, 1])

ax_w.plot(t_ms, x, color=BLUE, lw=0.5)
ax_w.plot(t_ms, np.abs(signal.hilbert(x)), color=INK, lw=0.8)
ax_w.set_ylabel("amplitude")
ax_w.set_yticks([-1, 0, 1])
ax_w.tick_params(labelbottom=False)
ax_w.set_title("(a) waveform and envelope", loc="left", fontsize=8, color=INK)

cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE, "#0a2a57"])  #one hue, white = below -40 dB
ax_s.pcolormesh(ts_ms, f / 1e3, P_db, cmap=cmap, vmin=-40, vmax=0, shading="auto", rasterized=True)
ax_s.grid(False)
for n, (st, sf, _) in enumerate(sweeps, 1):
    ax_s.plot(st, median_filter(sf, 11, mode="nearest") / 1e3, color=ORANGE, lw=1.2, ls="--")  #0.1 ms median: interference wiggle
    ax_s.annotate(f"sweep {n}: {sf[0] / 1e3:.0f} → {sf[-1] / 1e3:.0f} kHz", (st[0], sf[0] / 1e3),
                  xytext=(6, 4), textcoords="offset points", color=INK, fontsize=7.5)
ax_s.set_xlim(0, t_ms[-1])
ax_s.set_ylim(20, 110)
ax_s.set_xlabel("time (ms)")
ax_s.set_ylabel("frequency (kHz)")
ax_s.set_title("(c) spectrogram, 40 dB range, dashed: measured sweeps", loc="left", fontsize=8, color=INK)

ax_f.axhspan(*band10, color=BLUE, alpha=0.12, lw=0)
ax_f.plot(F_db, ff / 1e3, color=BLUE, lw=0.9)
ax_f.text(1, 109, f"peak {peak_khz:.1f} kHz\n−10 dB band (shaded):\n{band10[0]:.0f}–{band10[1]:.0f} kHz",
          color=INK, fontsize=7, va="top", ha="right")
ax_f.set_xlim(-40, 3)
ax_f.set_xlabel("power (dB)")
ax_f.tick_params(labelleft=False)
ax_f.set_title("(d) spectrum", loc="left", fontsize=8, color=INK)

ax_m.plot(lag_mm, ac_db, color=BLUE, lw=0.9)
ax_m.axhline(-3, color=MUTED, lw=0.6, ls=":")
ax_m.text(30, -5, f"−3 dB width\n{res_mm:.0f} mm", color=INK, fontsize=7, va="top")
ax_m.set_xlim(-150, 150)
ax_m.set_ylim(-30, 2)
ax_m.set_xlabel("range offset (mm)")
ax_m.set_ylabel("dB")
ax_m.set_title("(b) matched filter", loc="left", fontsize=8, color=INK)

for ext in ("pdf", "png"):
    fig.savefig(f"recordings/data/chirp_figure.{ext}", dpi=300)

#Simple one-column version: spectrogram only, colourful perceptual colormap
fig, ax = plt.subplots(figsize=(3.4, 2.1), constrained_layout=True)
mesh = ax.pcolormesh(ts_ms, f / 1e3, P_db, cmap="magma", vmin=-40, vmax=0, shading="auto", rasterized=True)
ax.grid(False)
ax.set_facecolor(plt.cm.magma(0))  #edges the 0.25 ms window does not reach
ax.set_xlim(0, 5.3)
ax.set_ylim(20, 100)
ax.set_xlabel("time (ms)")
ax.set_ylabel("frequency (kHz)")
fig.colorbar(mesh, ax=ax, label="power (dB)", ticks=[-40, -20, 0])
for ext in ("pdf", "png"):
    fig.savefig(f"recordings/data/chirp_simple.{ext}", dpi=300)
