"""pingcheck - record and analyse ultrasound pings with an AudioMoth.

    python pingcheck.py devices              # find the AudioMoth, test what works
    python pingcheck.py record               # record 5 s at 384 kHz to a WAV file
    python pingcheck.py check  FILE.wav      # is the high-frequency sound real?
    python pingcheck.py analyse FILE.wav     # pictures + find the pings
    python pingcheck.py selftest             # test the maths, no hardware needed

See README.md for a step-by-step guide.

Background (seesound.py has the same idea): on Windows, every program that
"shares" a microphone goes through the Windows mixer, which runs at its own
rate (48 kHz here). Audio passing through it loses everything above 24 kHz,
even if the program asked for 384 kHz. WASAPI "exclusive mode" skips the mixer.
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d

TARGET_RATE = 384000                  # what the AudioMoth is set to in AudioMoth Live
TEST_RATES = (384000, 192000, 48000)  # rates tried by `devices`
EXPECTED_KHZ = (47, 53)               # SensComp 7000 + Polaroid board: ~49.4 kHz
OS = platform.system()                # "Windows", "Darwin" (= macOS) or "Linux"


# ---------------------------------------------------------------- devices ---

def audiomoth_options():
    """Every way the computer offers to open the AudioMoth, best first.

    Each entry is (host API, mode, device number, extra settings, real), where
    'real' is True if the audio arrives untouched, False if it goes through
    the system mixer (which converts the rate), None if we can't tell.
    A "host API" is just one of the operating system's ways to talk to audio.
    """
    apis = sd.query_hostapis()
    opts = []
    for i, d in enumerate(sd.query_devices()):
        if not d["max_input_channels"] or "audiomoth" not in d["name"].lower():
            continue
        api = apis[d["hostapi"]]["name"]
        if "WASAPI" in api:
            opts.append((api, "exclusive", i, sd.WasapiSettings(exclusive=True), True))
            opts.append((api, "shared", i, None, False))
        elif "WDM-KS" in api:                 # talks to the driver directly
            opts.append((api, "direct", i, None, True))
        elif "Core Audio" in api:             # macOS: switch the device itself to 384 kHz,
            mac = sd.CoreAudioSettings(       # and refuse if macOS would convert instead
                change_device_parameters=True, fail_if_conversion_required=True)
            opts.append((api, "set device rate", i, mac, True))
        elif OS == "Windows":                 # MME, DirectSound: always via the mixer
            opts.append((api, "shared", i, None, False))
        else:
            opts.append((api, "default", i, None, None))
    rank = {True: 0, None: 1, False: 2}
    return sorted(opts, key=lambda o: rank[o[4]])


def opens(dev, rate, extra):
    """Can this device be opened at this rate? (Opening is not proof the audio
    is real - the mixer modes 'open' at any rate and convert behind the scenes.)"""
    try:
        sd.check_input_settings(device=dev, samplerate=rate, channels=1,
                                extra_settings=extra)
        return True
    except Exception:
        return False


def best_option(opts):
    """First option (best first) that opens at 384 kHz, or None."""
    return next((o for o in opts if opens(o[2], TARGET_RATE, o[3])), None)


def cmd_devices(a):
    apis = sd.query_hostapis()
    print(f"Operating system: {'macOS' if OS == 'Darwin' else OS}\n")
    print("Every microphone input the computer can see:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"]:
            print(f"  [{i:2}] {d['name'][:45]:45} {apis[d['hostapi']]['name']:20}"
                  f" default {d['default_samplerate']:>6.0f} Hz")

    opts = audiomoth_options()
    if not opts:
        sys.exit("\nNo AudioMoth found. Is it plugged in and running the USB "
                 "microphone firmware? If you just plugged it in, run this again.")

    print(f"\nAudioMoth: can each way of opening it do each sample rate?")
    head = "".join(f"{r // 1000:>5} kHz" for r in TEST_RATES)
    print(f"  {'dev':>3}  {'host API':20} {'mode':16}{head}   audio is real 384 kHz?")
    for api, mode, dev, extra, real in opts:
        cells = "".join(f"{'yes' if opens(dev, r, extra) else 'no':>9}" for r in TEST_RATES)
        note = {True: "yes, untouched", None: "unknown - use `check`",
                False: "NO - system mixer converts it"}[real]
        print(f"  {dev:>3}  {api:20} {mode:16}{cells}   {note}")

    # The WASAPI entry's default rate is the rate Windows' mixer runs this device at.
    mixer = [sd.query_devices(o[2])["default_samplerate"] for o in opts
             if "WASAPI" in o[0]]
    if mixer:
        print(f"\nWindows' mixer runs the AudioMoth at {mixer[0]:.0f} Hz. Anything marked"
              f" 'NO' above\nloses all sound above {mixer[0] / 2000:g} kHz, whatever"
              " rate it claims.\n(That's normal. Exclusive mode skips the mixer, which is why"
              " `record` uses it.)")

    best = best_option(opts)
    print()
    if best and best[4] is not False:
        print(f"BEST OPTION: {best[0]}, {best[1]} mode, at {TARGET_RATE} Hz.\n"
              "`record` will use this. Run `record`, then `check` the file to confirm.")
    elif best:
        print("PROBLEM: only modes that go through the system mixer opened at 384 kHz,\n"
              "so recordings over USB will NOT contain real ultrasound on this setup.")
    else:
        print(f"PROBLEM: nothing could open the AudioMoth at {TARGET_RATE} Hz.")
    if not best or best[4] is False:
        if OS == "Windows":
            print("Try: close AudioMoth Live, Audacity and anything else using the microphone,\n"
                  "then in Windows Sound settings > Recording > AudioMoth > Properties >\n"
                  "Advanced, tick 'Allow applications to take exclusive control'. Run again.")
        elif OS == "Darwin":
            print("macOS would not switch the AudioMoth to 384000 Hz. Open 'Audio MIDI Setup'\n"
                  "(Applications > Utilities), click the AudioMoth and choose 384,000 Hz under\n"
                  "Format. If 384,000 is not in the list, macOS can't do it over USB.")
        print("Fallback: record straight to the AudioMoth's SD card with the standard\n"
              "firmware, copy the WAV files over, and use `analyse` on them.")


# ----------------------------------------------------------------- record ---

def cmd_record(a):
    print("Before recording: close the AudioMoth Live app and Audacity - they can\n"
          "hold on to the microphone and block this program.\n")
    best = best_option(audiomoth_options())
    if best is None:
        sys.exit("Could not open the AudioMoth at 384 kHz. Run `devices` for details.")
    api, mode, dev, extra, real = best
    if real is False:
        print("WARNING: the only working mode goes through the system mixer, so this\n"
              "recording will NOT contain real ultrasound. Run `devices` for details.\n")
    out = Path(a.out or time.strftime("recording_%Y%m%d_%H%M%S.wav"))
    # Countdown, so there's time to step away and go quiet before recording starts
    for left in range(int(a.delay), 0, -1):
        print(f"\rRecording starts in {left:2d} s ", end="", flush=True)
        time.sleep(1)
    if a.delay:
        print("\r" + " " * 30 + "\r", end="")
    print(f"Recording {a.seconds:g} s at {TARGET_RATE} Hz using {api} ({mode})...")
    try:
        x = sd.rec(int(a.seconds * TARGET_RATE), samplerate=TARGET_RATE, channels=1,
                   dtype="int16", device=dev, extra_settings=extra, blocking=True)
    except sd.PortAudioError as e:
        sys.exit(f"Recording failed: {e}\nIs another program using the AudioMoth?")
    sf.write(out, x, TARGET_RATE, subtype="PCM_16")   # rate goes into the WAV header
    print(f"Saved {out}\n")
    check(out)                                        # prove the content is real


# ------------------------------------------------------------------ check ---

def load(path):
    """Read a WAV file. The sample rate comes from the file, never assumed."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x[:, 0], sr                                # AudioMoth is mono: 1st channel


def spectrum_db(x, sr):
    """How loud each frequency is, averaged over the whole file (in dB).
    Steps of about 100 Hz. Also returns a copy smoothed over ~1 kHz so that
    single spikes don't fool the cutoff search."""
    nper = min(1 << int(round(np.log2(sr / 100))), len(x))
    f, p = signal.welch(x, sr, nperseg=nper)
    db = 10 * np.log10(p + 1e-30)
    k = max(3, int(1000 / f[1]) | 1)                  # odd number of steps in 1 kHz
    return f, db, signal.medfilt(db, k)


def find_cliff(f, s):
    """Find a 'cliff': a frequency where the sound drops suddenly and stays low
    all the way to the top. Converting to a lower sample rate leaves exactly
    this; a real microphone fades out gradually instead.
    Returns (cliff frequency in Hz, how far it drops in dB)."""
    # ponytail: brute-force scan over ~2000 frequencies; fine for one spectrum
    df = f[1]
    w, near, gap = int(10000 / df), int(3000 / df), max(1, int(500 / df))
    lo, top = int(500 / df), int(0.95 * len(f))     # ignore DC and the very top edge
    loudest_above = np.maximum.accumulate(s[lo:top][::-1])[::-1]
    best = (0, 0.0)
    for i in range(lo + gap + 1, top - near):
        # big: the usual level below vs the loudest point anywhere above
        big = np.median(s[max(lo, i - w):i - gap]) - loudest_above[i + gap - lo]
        # sudden: the drop happens within a few kHz
        sudden = np.median(s[max(lo, i - near):i - gap]) - np.median(s[i + gap:i + near])
        if min(big, sudden) > best[1]:
            best = (i, min(big, sudden))
    i, drop = best
    if not drop:
        return f[-1], 0.0
    # Report where the cliff starts: the first point 6 dB below the normal level
    normal = np.median(s[max(lo, i - w):i - gap])
    start = max(lo, i - near)
    return f[start + np.argmax(s[start:i + near] < normal - 6)], drop


def possible_rates(edge):
    """Standard sample rates whose upper limit lands near this cutoff."""
    rates = (16000, 22050, 32000, 44100, 48000, 88200, 96000, 192000)
    hits = [r for r in rates if 0.4 * r <= edge <= 0.52 * r]
    return " or ".join(f"{r / 1000:g} kHz" for r in hits) or f"about {2 * edge / 1000:.0f} kHz"


def flat_tops(x):
    """Count places where the sound is flattened against a ceiling (overload).
    The ceiling can sit a little below the file's maximum, because the
    AudioMoth's amplifier can saturate before the recording does. Ultrasound
    can't put two samples in a row this close to its peak (at 384 kHz the next
    sample after a 49 kHz peak is only ~70% as high), so a pair stuck there
    means the top was cut off."""
    # ponytail: a loud tone below ~10 kHz near full scale would also count
    peak = np.abs(x).max()
    if peak < 0.5:
        return 0
    stuck = np.abs(x) >= 0.97 * peak
    return int(np.sum(stuck[1:] & stuck[:-1] & (np.sign(x[1:]) == np.sign(x[:-1]))))


def check(path):
    """Look at what is actually in the file instead of trusting the header."""
    x, sr = load(path)
    nyq = sr / 2                                      # highest frequency the file can hold
    print(f"File: {path}")
    print(f"Sample rate in the file header: {sr} Hz -> can hold up to {nyq / 1000:g} kHz")
    if not np.any(x):
        print("RESULT: the file is completely silent.")
        return False

    flat = flat_tops(x)
    if flat >= 10:
        print(f"WARNING: OVERLOADED. The sound is flattened against a ceiling in {flat} places\n"
              f"(at {np.abs(x).max() * 100:.0f}% of the maximum), so the loudest parts are "
              "distorted. Move the\n"
              "AudioMoth further away, point the transducer off to the side, or lower the\n"
              "gain in the AudioMoth USB Microphone App (switch at USB/OFF while setting it).")

    f, db, s = spectrum_db(x, sr)
    ok = f > 500
    floor = np.percentile(s[ok], 5)                   # the quietest part = background
    # unsmoothed, so pure tones count; the top 5% is skipped (electronic spikes live there)
    loud = np.flatnonzero(ok & (f < 0.95 * nyq) & (db > floor + 10))
    highest = f[loud[-1]] if len(loud) else nyq
    cliff, drop = find_cliff(f, s)

    converted = drop >= 20 and cliff < 0.9 * nyq
    if converted:
        print(f"RESULT: CONVERTED. The sound stops dead at {cliff / 1000:.1f} kHz (drops "
              f"{drop:.0f} dB)\nand nothing comes back above it. The header says "
              f"{sr / 1000:g} kHz, but somewhere along the way\nthe audio went through "
              f"{possible_rates(cliff)} and lost everything higher.")
        if OS == "Windows":
            print("What to change: record with `python pingcheck.py record` (it uses WASAPI\n"
                  "exclusive mode, which skips the Windows mixer). Audacity can't do\n"
                  "exclusive mode, but it can open and display the WAV files fine.")
        elif OS == "Darwin":
            print("What to change: in Audio MIDI Setup set the AudioMoth to 384,000 Hz,\n"
                  "then record with `python pingcheck.py record`.")
        print("Fallback: record to the AudioMoth's SD card and `analyse` those files.")
    elif nyq <= 24000:
        print(f"RESULT: LOW RATE. The file itself is only {sr} Hz, so it can never hold\n"
              "ultrasound. Record at 384 kHz.")
    else:
        print(f"RESULT: REAL. There is no sudden cliff anywhere below {0.9 * nyq / 1000:.0f} kHz, "
              f"so nothing cut\nthis file down; it really holds frequencies up to "
              f"{nyq / 1000:g} kHz.")
        print(f"Highest frequency clearly above the background: {highest / 1000:.1f} kHz")
    return not converted


# ---------------------------------------------------------------- analyse ---

def peak_freq(seg, sr, fmin):
    """Strongest frequency (Hz) in a short piece of audio, ignoring below fmin."""
    n = max(1 << 17, len(seg))                        # zero-padding = finer steps
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    fr = np.fft.rfftfreq(n, 1 / sr)
    mag[fr < fmin] = 0
    return fr[mag.argmax()]


def find_pings(x, sr, fmin, threshold_db, merge_ms):
    """Find pings: throw away sound below fmin (voices, fans), follow the
    loudness of what is left (the 'envelope'), and mark every stretch that is
    threshold_db louder than the usual background.  Returns list of
    (start, stop) sample numbers and the envelope."""
    sos = signal.butter(4, fmin, "highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x).astype(np.float32)
    power = uniform_filter1d(y * y, max(1, int(sr * 0.0002)))   # 0.2 ms smoothing
    env = np.sqrt(np.maximum(power, 0))      # rounding can dip a hair below zero
    background = max(np.median(env), 1e-12)
    loud = env > background * 10 ** (threshold_db / 20)
    edges = np.flatnonzero(np.diff(np.r_[0, loud, 0].astype(np.int8)))
    pings = []
    for s, e in zip(edges[::2], edges[1::2]):        # (start, stop) pairs
        if pings and s - pings[-1][1] < merge_ms / 1000 * sr:
            pings[-1][1] = e                          # too close: same ping (ringing)
        else:
            pings.append([s, e])
    # a real ping lasts ~0.3 ms or more; shorter blips are noise flickering
    pings = [p for p in pings if p[1] - p[0] >= 0.0001 * sr]
    return pings, env


def save(fig, png):
    """Save a picture. OneDrive sometimes locks a file for a moment while it
    syncs; wait and retry, then fall back to a new name rather than crash."""
    for _ in range(3):
        try:
            fig.savefig(png, dpi=120, bbox_inches="tight")
            return png
        except OSError:
            time.sleep(1)
    png = png.with_name(png.stem + time.strftime("_%H%M%S") + png.suffix)
    fig.savefig(png, dpi=120, bbox_inches="tight")
    return png


def cmd_analyse(a):
    import matplotlib
    matplotlib.use("Agg")                             # save pictures, don't open windows
    import matplotlib.pyplot as plt

    path = Path(a.file)
    real = check(path)
    print()
    x, sr = load(path)
    nyq = sr / 2
    fmin = a.fmin * 1000
    if fmin >= nyq:
        print(f"This file only goes up to {nyq / 1000:g} kHz, so it can't contain pings at "
              f"~50 kHz.\nLooking at everything above 1 kHz instead.")
        fmin = 1000

    # 1) Spectrogram: time left-to-right, frequency bottom-to-top, colour = loudness
    f, t, S = signal.spectrogram(x, sr, nperseg=1024, noverlap=512)
    group = int(np.ceil(S.shape[1] / 4000))           # long files: squeeze to 4000 columns,
    n = S.shape[1] // group                           # keeping the loudest so pings survive
    if n:
        S = S[:, :n * group].reshape(len(f), n, group).max(axis=2)
    S = 10 * np.log10(S + 1e-20)
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, len(x) / sr, 0, nyq / 1000],
                   vmin=np.percentile(S, 5), vmax=S.max())
    fig.colorbar(im, label="loudness (dB)")
    ax.set(xlabel="time (s)", ylabel="frequency (kHz)",
           title=f"{path.name} - spectrogram, {sr / 1000:g} kHz sample rate")
    spec_png = path.with_name(path.stem + "_spectrogram.png")
    spec_png = save(fig, spec_png)
    plt.close(fig)

    # 2) Spectrum: average loudness per frequency, with the main peak labelled
    f, db, _ = spectrum_db(x, sr)
    search = f >= fmin
    pk = np.flatnonzero(search)[db[search].argmax()]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(f / 1000, db, lw=1, color="#3b6fd4")
    ax.plot(f[pk] / 1000, db[pk], "v", ms=9, color="#202020")
    ax.annotate(f"{f[pk] / 1000:.2f} kHz", (f[pk] / 1000, db[pk]), xytext=(8, 4),
                textcoords="offset points", fontsize=11, color="#202020")
    if fmin > 1000:
        ax.axvline(fmin / 1000, ls="--", lw=1, color="#999999")
        ax.text(fmin / 1000, ax.get_ylim()[0], " ignored below", va="bottom", color="#777777")
    ax.set(xlim=(0, nyq / 1000), xlabel="frequency (kHz)", ylabel="loudness (dB)",
           title=f"{path.name} - frequency spectrum")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    sp_png = path.with_name(path.stem + "_spectrum.png")
    sp_png = save(fig, sp_png)
    plt.close(fig)
    print(f"Saved {spec_png.name} and {sp_png.name}")
    print(f"Strongest frequency above {fmin / 1000:g} kHz: {f[pk] / 1000:.2f} kHz\n")

    # 3) Pings
    pings, env = find_pings(x, sr, fmin, a.threshold, a.merge)
    if not pings:
        print("VERDICT: No pings found. Is the transducer running and pointed at the\n"
              "AudioMoth? If the pings are faint, try a lower --threshold (e.g. 8).")
        return
    starts = np.array([s for s, _ in pings]) / sr
    rows = []
    for s, e in pings:
        seg = x[s:s + max(64, min(e - s, int(0.001 * sr)))]   # first 1 ms: before echoes
        rows.append((s / sr, (e - s) / sr * 1000, peak_freq(seg, sr, fmin) / 1000,
                     20 * np.log10(env[s:e].max() + 1e-12)))
    gaps = np.diff(starts) * 1000
    print(f"{'#':>4} {'start (s)':>10} {'length (ms)':>12} {'freq (kHz)':>11} "
          f"{'level (dB)':>11} {'to next (ms)':>13}")
    print("(freq is measured over the first 1 ms of each ping, before echoes arrive)")
    for i, (st, ln, fr, lv) in enumerate(rows[:a.show]):
        nxt = f"{gaps[i]:13.1f}" if i < len(gaps) else f"{'-':>13}"
        print(f"{i + 1:>4} {st:10.4f} {ln:12.2f} {fr:11.2f} {lv:11.1f} {nxt}")
    if len(rows) > a.show:
        print(f"     ... and {len(rows) - a.show} more (use --show to list more)")

    # 4) Plain-English verdict
    fk = np.median([r[2] for r in rows])
    every = f", every {np.median(gaps):.0f} ms" if len(gaps) else ""
    print(f"\nVERDICT: {len(rows)} ping{'s' * (len(rows) > 1)} found at {fk:.1f} kHz{every}.",
          end=" ")
    if EXPECTED_KHZ[0] <= fk <= EXPECTED_KHZ[1]:
        print("This matches the transducer (about 49-50 kHz).")
    else:
        print(f"This does NOT match the transducer (expected {EXPECTED_KHZ[0]}-"
              f"{EXPECTED_KHZ[1]} kHz).")
    if len(gaps) > 2 and np.sum(gaps < 0.5 * np.median(gaps)):
        print("Some gaps are much shorter than the rest, so some entries are not real pings.\n"
              "Check the spectrogram: they may be echoes (try a bigger --merge, e.g. 50) or\n"
              "other ultrasonic noises like rustling or clicks (try a higher --threshold).")
    if flat_tops(x) >= 10:
        print("Careful: the recording is overloaded (see WARNING above), so the frequencies\n"
              "are distorted. Fix the level and record again before trusting them.")
    if not real:
        print("Careful: `check` says this file was converted, so the result is unreliable.")


# -------------------------------------------------------------- reference ---

def between_pings(x, sr, pings, skip_ms=150):
    """The stretches between pings, once each ping's echoes have died away."""
    starts = [s for s, _ in pings] + [len(x)]
    edges = [(0, starts[0] - int(0.005 * sr))]
    edges += [(s + int(skip_ms / 1000 * sr), nxt - int(0.005 * sr))
              for s, nxt in zip(starts[:-1], starts[1:])]
    return [x[a:b] for a, b in edges if b - a > 0.1 * sr]


def steady_tones(parts, sr, fmin):
    """Narrow, steady tones (electronic whine) in a list of audio stretches.
    Returns {frequency: dB above the smooth background under it}."""
    nper = min(1 << 15, min(len(p) for p in parts))     # ~12 Hz steps at 384 kHz
    p = np.mean([signal.welch(part, sr, nperseg=nper)[1] for part in parts], axis=0)
    f = np.fft.rfftfreq(nper, 1 / sr)
    db = 10 * np.log10(p + 1e-30)
    base = signal.medfilt(db, int(2000 / f[1]) | 1)    # background, smoothed over 2 kHz
    pk, _ = signal.find_peaks(db - base, height=10, distance=max(1, int(200 / f[1])))
    pk = pk[(f[pk] >= fmin) & (f[pk] < 0.95 * sr / 2)]
    return {f[i]: db[i] - base[i] for i in pk}


def average_pings(y, sr, pings, pre_ms=2, post_ms=50, max_shift_ms=0.3):
    """Line every ping up exactly and average them. The ping is the same each
    time, so it adds up; noise and tones that don't keep step with the pings
    cancel out (60 pings = noise about 18 dB lower).
    Returns (aligned pings as rows, their average)."""
    # ponytail: whole-sample alignment; at 50 kHz half a sample of jitter costs
    # well under 1 dB. Upsample before correlating if the average looks smeared.
    pre, post, m = (int(ms / 1000 * sr) for ms in (pre_ms, post_ms, max_shift_ms))
    wide = np.array([y[s - pre - m:s + post + m] for s, _ in pings
                     if s - pre - m >= 0 and s + post + m <= len(y)])
    if not len(wide):
        return None, None
    rows = wide[:, m:-m]                               # first guess: threshold crossings
    for _ in range(2):                                 # line up on the average, twice
        avg = rows.mean(axis=0)
        k = [np.argmax(signal.correlate(w, avg, mode="valid")) for w in wide]
        rows = np.array([w[i:i + len(avg)] for w, i in zip(wide, k)])
    return rows, rows.mean(axis=0)


def describe(avg, sr, fmin):
    """Measure the averaged ping: first to last moment within 20 dB of its
    peak, and how its pitch moves, in 0.2 ms slices. Quiet dips inside the
    ping don't end it. In an echoey room, strong echoes count as part of it,
    so make references in a quiet, non-echoey room."""
    env = np.sqrt(np.maximum(uniform_filter1d(avg * avg, int(1e-4 * sr)), 0))
    loud = np.flatnonzero(env > env.max() / 10)        # within 20 dB of the peak
    on, end = int(loud[0]), int(loud[-1]) + 1
    win, step, n = int(2e-4 * sr), int(1e-4 * sr), 1 << 13
    fr = np.fft.rfftfreq(n, 1 / sr)
    track = []                                         # (ms after start, kHz, dB)
    for a in range(on, max(on + 1, end - win), step):
        mag = np.abs(np.fft.rfft(avg[a:a + win] * np.hanning(win), n))
        mag[fr < fmin] = 0
        track.append(((a - on) / sr * 1000, fr[mag.argmax()] / 1000,
                      20 * np.log10(mag.max() + 1e-12)))
    best = max(t[2] for t in track)
    track = [t for t in track if t[2] > best - 20]    # drop slices lost in the noise
    first, last = [t[1] for t in track[:3]], [t[1] for t in track[-3:]]
    return dict(on=on, end=end, ms=(end - on) / sr * 1000, track=track,
                start_khz=np.median(first), end_khz=np.median(last),
                loudest_khz=max(track, key=lambda t: t[2])[1])


def cmd_reference(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    quiet, pings_file = Path(a.quiet), Path(a.pings)
    for p in (quiet, pings_file):
        check(p)
        print()
    xq, srq = load(quiet)
    x, sr = load(pings_file)
    if srq != sr:
        sys.exit(f"The two files have different sample rates ({srq} and {sr} Hz). "
                 "Record both the same way.")
    fmin = a.fmin * 1000
    hp = signal.sosfiltfilt(signal.butter(4, fmin, "highpass", fs=sr, output="sos"), x)

    # 1) Find the pings and check they are regular
    pings, _ = find_pings(x, sr, fmin, a.threshold, a.merge)
    if len(pings) < 2:
        sys.exit("Fewer than 2 pings found in the ping recording - nothing to average.")
    gaps = np.diff([s for s, _ in pings]) / sr * 1000
    print(f"PINGS: {len(pings)} found, every {np.median(gaps):.1f} ms "
          f"(shortest {gaps.min():.1f}, longest {gaps.max():.1f} ms).")
    if gaps.max() - gaps.min() > 0.1 * np.median(gaps):
        print("  The gaps are uneven - some entries may be noise or missed pings. "
              "Check the\n  spectrogram from `analyse`, or adjust --threshold.")
    if len(find_pings(xq, sr, fmin, a.threshold, a.merge)[0]) > 2:
        print("  Note: the quiet recording also has ping-like sounds in it. Was the board off?")

    # 2) Steady tones: which were already there, which come with the running board
    tq = steady_tones([xq], sr, fmin)
    tb = steady_tones(between_pings(x, sr, pings), sr, fmin)
    near = lambda f0, d: next((v for f, v in d.items() if abs(f - f0) < 100), None)
    rows = {}
    for f0 in sorted(set(tq) | set(tb)):
        if not any(abs(f0 - f) < 100 for f in rows):
            rows[f0] = (near(f0, tq), near(f0, tb))
    strongest = sorted(rows, key=lambda f: -max(v or 0 for v in rows[f]))[:a.tones]
    print(f"\nSTEADY TONES above {a.fmin:g} kHz (dB above the background hiss; '-' = not there):")
    print(f"  {'kHz':>8}  {'quiet file':>10}  {'between pings':>13}   where it comes from")
    for f0 in sorted(strongest):
        q, b = rows[f0]
        src = ("only while the board runs" if q is None else
               "always there (room, AudioMoth or PC)" if b is not None else
               "only in the quiet recording")
        cell = lambda v: f"{v:.0f}" if v is not None else "-"
        print(f"  {f0 / 1000:8.2f}  {cell(q):>10}  {cell(b):>13}   {src}")
    if not rows:
        print("  none - the background is clean.")
    board = [f0 for f0, (q, b) in rows.items() if q is None]

    # 3) Average all pings into one clean reference ping
    aligned, avg = average_pings(hp, sr, pings, post_ms=a.window)
    d = describe(avg, sr, fmin)
    pre = int(0.002 * sr)

    # Energy per frequency in the ping, minus the noise that was there anyway.
    # The noise sample comes from between the pings, so it includes the board.
    seg = slice(d["on"], d["end"])
    L = d["end"] - d["on"]
    w = np.hanning(L)
    fr = np.fft.rfftfreq(L, 1 / sr)
    p_ping = np.mean(np.abs(np.fft.rfft(aligned[:, seg] * w, axis=1)) ** 2, axis=0)
    gaps_hp = np.concatenate(between_pings(hp, sr, pings))
    starts = np.linspace(0, len(gaps_hp) - L, 200).astype(int)
    p_bg = np.mean([np.abs(np.fft.rfft(gaps_hp[s:s + L] * w)) ** 2 for s in starts], axis=0)
    clean = 10 * np.log10(np.maximum(p_ping - p_bg, 1e-30))
    ok = fr >= fmin
    pk = np.flatnonzero(ok)[clean[ok].argmax()]
    band = lambda dbs: fr[ok & (clean > clean[pk] - dbs)] / 1000
    snr = 10 * np.log10(np.sum(p_ping[ok]) / np.sum(p_bg[ok]))

    print(f"\nREFERENCE PING ({len(aligned)} pings lined up and averaged; "
          f"noise about {10 * np.log10(len(aligned)):.0f} dB lower than in one ping):")
    print(f"  length (within 20 dB of its peak): {d['ms']:.2f} ms")
    print(f"  pitch at the start: {d['start_khz']:.1f} kHz, at the end: {d['end_khz']:.1f} kHz, "
          f"at its loudest: {d['loudest_khz']:.1f} kHz")
    print(f"  strongest frequency after removing background: {fr[pk] / 1000:.2f} kHz")
    print(f"  within 3 dB of that: {band(3).min():.1f}-{band(3).max():.1f} kHz; "
          f"within 10 dB: {band(10).min():.1f}-{band(10).max():.1f} kHz")
    print(f"  one ping is {snr:.0f} dB louder than the background over the same time")
    print("  pitch over time (every 0.5 ms):")
    for t in d["track"][::5]:
        print(f"    +{t[0]:4.1f} ms  {t[1]:6.1f} kHz")

    # 4) Save the reference and a picture of it
    out = pings_file.with_name(pings_file.stem + "_reference")
    sf.write(out.with_suffix(".wav"), (avg / max(np.abs(avg).max(), 1e-12)).astype(np.float32),
             sr, subtype="FLOAT")
    t_ms = (np.arange(len(avg)) - pre) / sr * 1000
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 11))
    a1.plot(t_ms, avg, lw=0.6, color="#3b6fd4")
    a1.axvspan(t_ms[d["on"]], t_ms[min(d["end"], len(avg) - 1)], color="#3b6fd4", alpha=0.1)
    a1.set(xlabel="time (ms)", ylabel="sound pressure (raw)",
           title=f"Reference ping: {len(aligned)} pings averaged (shaded: within 20 dB of peak)")
    ff, tt, S = signal.spectrogram(avg, sr, nperseg=128, noverlap=120, nfft=1024)
    S = 10 * np.log10(S + 1e-20)
    a2.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=S.max() - 60, vmax=S.max(),
              extent=[tt[0] * 1000 - 2, tt[-1] * 1000 - 2, 0, sr / 2000])
    a2.set(xlabel="time (ms)", ylabel="frequency (kHz)", ylim=(0, min(125, sr / 2000)),
           title="Pitch over time")
    p_bg_db = 10 * np.log10(p_bg + 1e-30)
    a3.plot(fr / 1000, 10 * np.log10(p_ping + 1e-30), lw=1, color="#3b6fd4", label="ping")
    a3.plot(fr / 1000, p_bg_db, lw=1, color="#999999", label="background (between pings)")
    for f0 in board:
        a3.axvline(f0 / 1000, ls=":", lw=1, color="#c0392b")
    a3.set(xlim=(0, sr / 2000), ylim=(np.percentile(p_bg_db[ok], 5) - 10, None),
           xlabel="frequency (kHz)", ylabel="energy (dB)",
           title="Ping vs background (dotted red: steady tones only present while the board runs)")
    a3.legend(frameon=False)
    for ax in (a1, a3):
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    png = save(fig, out.with_suffix(".png"))
    plt.close(fig)
    print(f"\nSaved {out.with_suffix('.wav').name} (the averaged ping, to compare future "
          f"recordings with) and {png.name}")


# --------------------------------------------------------------- selftest ---

def selftest():
    """Fake recordings with known answers; fails loudly if the maths breaks."""
    rng = np.random.default_rng(0)
    sr = 384000
    tmp = Path(__file__).with_name("_selftest.wav")

    # Real 384 kHz noise, louder at low frequencies, plus a 50 kHz tone: REAL
    x = 0.01 * rng.standard_normal(sr)
    x += signal.sosfilt(signal.butter(2, 5000, fs=sr, output="sos"), 0.3 * rng.standard_normal(sr))
    x += 0.05 * np.sin(2 * np.pi * 50000 * np.arange(sr) / sr)
    sf.write(tmp, x.astype(np.float32), sr, subtype="PCM_16")
    assert check(tmp), "real 384 kHz audio was called converted"

    # Noise made at 48 kHz then stretched to 384 kHz, like the Windows mixer does
    y = signal.resample_poly(0.1 * rng.standard_normal(48000), 8, 1)
    sf.write(tmp, y.astype(np.float32), sr, subtype="PCM_16")
    assert not check(tmp), "48 kHz audio in a 384 kHz file was not caught"
    f, _, s = spectrum_db(*load(tmp))
    assert 19000 < find_cliff(f, s)[0] < 25000, find_cliff(f, s)

    # 0.5 ms pings at 49.6 kHz every 100 ms over faint noise
    t = np.arange(int(0.5e-3 * sr)) / sr
    burst = 0.3 * np.sin(2 * np.pi * 49600 * t) * np.hanning(len(t))
    z = 0.002 * rng.standard_normal(sr)
    for k in range(10):
        z[int(k * 0.1 * sr) + 1000:][:len(t)] += burst
    pings, _ = find_pings(z, sr, 20000, 15, 20)
    assert len(pings) == 10, len(pings)
    starts = np.array([p[0] for p in pings]) / sr
    assert np.allclose(np.diff(starts), 0.1, atol=1e-4)
    s, e = pings[0]
    assert abs(peak_freq(z[s:e], sr, 20000) - 49600) < 300

    # Overload: clean loud pings are fine, the same pings cut off at 0.6 are not
    assert flat_tops(z * 3) < 10, flat_tops(z * 3)
    assert flat_tops(np.clip(z * 3, -0.6, 0.6)) >= 10

    # Reference: a 3 ms chirp from 70 to 40 kHz every second, buried in noise,
    # with a 30 kHz tone always there and a 61.5 kHz tone only from the "board"
    n = 6 * sr
    tt = np.arange(n) / sr
    quiet = 0.003 * rng.standard_normal(n) + 0.002 * np.sin(2 * np.pi * 30000 * tt)
    loud = 0.003 * rng.standard_normal(n) + 0.002 * np.sin(2 * np.pi * 30000 * tt)
    loud += 0.002 * np.sin(2 * np.pi * 61500 * tt)
    tc = np.arange(int(3e-3 * sr)) / sr
    chirp = 0.08 * signal.chirp(tc, 70000, tc[-1], 40000) * np.hanning(len(tc))
    for k in range(5):
        loud[int((k + 0.5) * sr) + k * 7:][:len(tc)] += chirp     # a little timing jitter
    pings, _ = find_pings(loud, sr, 20000, 15, 20)
    assert len(pings) == 5, len(pings)
    tq = steady_tones([quiet], sr, 20000)
    tb = steady_tones(between_pings(loud, sr, pings), sr, 20000)
    has = lambda d, f0: any(abs(f - f0) < 100 for f in d)
    assert has(tq, 30000) and has(tb, 30000), (tq, tb)
    assert has(tb, 61500) and not has(tq, 61500), (tq, tb)
    rows, avg = average_pings(loud, sr, pings)
    d = describe(avg, sr, 20000)
    assert 62 < d["start_khz"] < 72 and 38 < d["end_khz"] < 48, d
    assert 1.5 < d["ms"] < 3.5, d["ms"]
    tmp.unlink()
    print("\nselftest ok")


# ------------------------------------------------------------------- main ---

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="find the AudioMoth and test what works")
    r = sub.add_parser("record", help="record a WAV file at 384 kHz")
    r.add_argument("--seconds", type=float, default=5, help="how long (default 5)")
    r.add_argument("--out", help="file name (default: recording_<date>_<time>.wav)")
    r.add_argument("--delay", type=float, default=15,
                   help="seconds to wait before recording starts (default 15, 0 = none)")
    c = sub.add_parser("check", help="is the high-frequency sound in a file real?")
    c.add_argument("file")
    an = sub.add_parser("analyse", help="spectrogram, spectrum and ping detection")
    an.add_argument("file")
    an.add_argument("--fmin", type=float, default=20,
                    help="ignore sound below this many kHz, e.g. voices (default 20)")
    an.add_argument("--threshold", type=float, default=15,
                    help="dB above the background that counts as a ping (default 15)")
    an.add_argument("--merge", type=float, default=20,
                    help="join bursts closer than this many ms into one ping, so a "
                         "ping's echoes don't count as new pings (default 20)")
    an.add_argument("--show", type=int, default=50, help="max pings to list (default 50)")
    rf = sub.add_parser("reference", help="compare a quiet recording with a ping recording: "
                        "find board noise and average the pings into one clean reference")
    rf.add_argument("quiet", help="recording without pings")
    rf.add_argument("pings", help="recording with pings")
    rf.add_argument("--fmin", type=float, default=20, help="ignore below this many kHz (default 20)")
    rf.add_argument("--threshold", type=float, default=15, help="as for analyse (default 15)")
    rf.add_argument("--merge", type=float, default=20, help="as for analyse (default 20)")
    rf.add_argument("--window", type=float, default=50,
                    help="ms of audio kept after each ping start, echoes included (default 50)")
    rf.add_argument("--tones", type=int, default=20, help="max steady tones to list (default 20)")
    sub.add_parser("selftest", help="test the maths with fake recordings")
    a = p.parse_args()

    if a.cmd == "devices":
        cmd_devices(a)
    elif a.cmd == "record":
        cmd_record(a)
    elif a.cmd == "check":
        check(a.file)
    elif a.cmd == "analyse":
        cmd_analyse(a)
    elif a.cmd == "reference":
        cmd_reference(a)
    else:
        selftest()


if __name__ == "__main__":
    main()
