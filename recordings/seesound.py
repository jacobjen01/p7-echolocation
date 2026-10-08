"""Live spectrogram - "see" the sound around you, all 192 kHz of it.

    python seesound.py                 # AudioMoth at 384 kHz, exclusive mode
    python seesound.py --fmax 24       # crop the view to the audible band
    python seesound.py --hop 4         # finer in time, coarser in frequency
    python seesound.py --list          # what inputs exist
    python seesound.py --selftest      # no hardware needed

Exclusive mode takes the device away from Windows, which is the whole point:
the shared mixer resamples the AudioMoth to 48 kHz and back, so in shared mode
everything above 24 kHz is interpolation noise rather than sound.

Close the window or Ctrl+C to stop.
"""
import argparse, queue, signal, sys, time
import numpy as np
import sounddevice as sd

RATES = (384000, 250000, 192000, 96000, 48000, 44100)


def find_device(pattern="audiomoth"):
    """Prefer the WASAPI entry: only exclusive mode bypasses the Windows mixer,
    which otherwise resamples the AudioMoth down to 48 kHz and back up, leaving
    nothing but interpolation noise above 24 kHz."""
    apis, fallback = sd.query_hostapis(), None
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] and pattern.lower() in d["name"].lower():
            if "wasapi" in apis[d["hostapi"]]["name"].lower():
                return i
            fallback = i if fallback is None else fallback
    return fallback


def is_wasapi(device):
    api = sd.query_hostapis()[sd.query_devices(device)["hostapi"]]["name"]
    return "wasapi" in api.lower()


def best_rate(device, extra=None):
    for sr in RATES:
        try:
            sd.check_input_settings(device=device, samplerate=sr, channels=1,
                                    extra_settings=extra)
            return sr
        except Exception:
            pass
    return int(sd.query_devices(device)["default_samplerate"])


def spectrum(block):
    """One spectrogram column in dBFS (0 dB = full-scale sine)."""
    w = np.hanning(len(block))
    mag = np.abs(np.fft.rfft(block * w)) / (w.sum() / 2)
    return 20 * np.log10(mag + 1e-10)


def selftest():
    sr, n = 48000, 4096
    f = 86 * sr / n                                     # bin-centred, no scalloping
    t = np.arange(n) / sr
    s = spectrum(0.5 * np.sin(2 * np.pi * f * t))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    assert freqs[s.argmax()] == f, freqs[s.argmax()]
    assert abs(s.max() - -6.02) < 0.5, s.max()          # 0.5 amplitude -> -6 dBFS
    assert np.median(s) < -60, np.median(s)             # noise floor elsewhere
    print("selftest ok")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", help="index or name substring (default: AudioMoth)")
    p.add_argument("--rate", type=int, help="samples/s (default: highest accepted)")
    p.add_argument("--seconds", type=float, default=5.0, help="time window shown")
    p.add_argument("--fmax", type=float, help="top of frequency axis, kHz")
    p.add_argument("--floor", type=float, default=-100, help="dBFS shown as black")
    p.add_argument("--gain", type=float, default=0, help="dB added to display")
    p.add_argument("--hop", type=float, default=16,
                   help="ms of audio per spectrogram column (smaller = faster, "
                        "coarser in frequency)")
    p.add_argument("--fps", type=float, default=25, help="screen redraws per second")
    p.add_argument("--maxrows", type=int, default=512, help="image rows (screen pixels)")
    p.add_argument("--maxcols", type=int, default=800, help="image columns")
    p.add_argument("--decay", type=float, default=30,
                   help="dB per second the peak-hold line falls back (0 = freeze)")
    p.add_argument("--shared", action="store_true",
                   help="share the device with Windows instead of taking it "
                        "exclusively - convenient, but the mixer then resamples "
                        "everything above 24 kHz into nothing")
    p.add_argument("--list", action="store_true")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()

    if a.selftest:
        return selftest()
    if a.list:
        return print(sd.query_devices())

    if a.device is None:
        dev = find_device()
        if dev is None:
            sys.exit("No AudioMoth found. Try --list then --device <n>.")
    else:
        dev = int(a.device) if a.device.isdigit() else find_device(a.device)
    extra = (sd.WasapiSettings(exclusive=True)
             if is_wasapi(dev) and not a.shared else None)
    rate = a.rate or best_rate(dev, extra)
    if extra is None:
        print("WARNING: shared mode - the Windows mixer resamples this device, "
              "so anything above 24 kHz is interpolation noise, not sound.")

    # --hop ms per column, rounded to a power of two
    nfft = 1 << max(6, round(np.log2(rate * a.hop / 1000)))
    freqs = np.fft.rfftfreq(nfft, 1 / rate) / 1000
    top = int(np.searchsorted(freqs, a.fmax)) if a.fmax else len(freqs)

    # Drawing an image with more pixels than the screen shows is pure redraw
    # cost, and redraw is the whole cost here (the FFTs are ~0.3% of a core).
    # Pool bins into --maxrows rows and spectra into --maxcols columns, taking
    # the max of each group so narrow clicks survive the squeeze.
    fbin = max(1, top // a.maxrows)
    rows = max(2, top // fbin)
    top = rows * fbin
    fdisp = freqs[:top].reshape(rows, fbin).mean(axis=1)
    group = max(1, int(np.ceil(a.seconds * rate / nfft / a.maxcols)))
    ncols = max(2, int(a.seconds * rate / nfft / group))
    lo = int(np.searchsorted(fdisp, 0.05))   # skip DC offset in the readout
    img = np.full((rows, ncols), a.floor, dtype=np.float32)
    print(f"{rate/1000:g} kHz, {nfft}-pt FFT -> {1000*nfft*group/rate:.1f} ms/column,"
          f" {rate/nfft*fbin:.0f} Hz rows, {rows}x{ncols} image")

    import pyqtgraph as pg

    q = queue.Queue()
    buf = np.full((ncols, rows), a.floor, dtype=np.float32)   # (time, frequency)
    name = sd.query_devices(dev)["name"]
    cmap = pg.colormap.get("magma", source="matplotlib")
    pg.mkQApp(name)
    win = pg.GraphicsLayoutWidget(show=True, size=(1100, 800), title=name)

    readout = win.addLabel("", row=0, col=0, colspan=2)
    sgram = win.addPlot(row=1, col=0)
    sgram.setLabels(bottom="seconds ago", left="kHz",
                    top=f"{rate/1000:g} kHz  |  {1000*nfft*group/rate:.1f} ms/column")
    sgram.setMouseEnabled(False, False)
    im = pg.ImageItem(buf, axisOrder="col-major")
    im.setColorMap(cmap)
    im.setLevels((a.floor, 0))
    im.setRect(-a.seconds, 0, a.seconds, freqs[top - 1])
    sgram.addItem(im)
    win.addItem(pg.ColorBarItem(values=(a.floor, 0), colorMap=cmap, label="dBFS",
                                interactive=False), row=1, col=1)

    # lower panel: spectrum right now, plus a decaying peak hold
    hold = np.full(rows, a.floor, dtype=np.float32)
    spec = win.addPlot(row=2, col=0)
    spec.addLegend(offset=(10, 10), labelTextSize="8pt")
    spec.setLabels(bottom="kHz", left="dBFS")
    spec.setXRange(0, freqs[top - 1], padding=0)
    spec.setYRange(a.floor, 0, padding=0)
    spec.showGrid(x=True, y=True, alpha=0.3)
    hold_line = spec.plot(fdisp, hold, pen=pg.mkPen("#999999"), name="peak hold")
    now_line = spec.plot(fdisp, hold, pen=pg.mkPen("#ff9020"), name="now")
    win.ci.layout.setRowStretchFactor(1, 3)
    win.ci.layout.setRowStretchFactor(2, 2)

    def cb(indata, frames, tinfo, status):
        q.put(indata[:, 0].copy())

    pending = []
    clock = [time.perf_counter(), 0.0]      # last frame, smoothed frame interval

    def update():
        nonlocal buf, hold
        while not q.empty():
            pending.append(spectrum(q.get())[:top].reshape(rows, fbin).max(axis=1))
        n = len(pending) // group
        if not n:
            return
        new = np.array(pending[:n * group]).reshape(n, group, rows).max(axis=1)
        del pending[:n * group]
        new = new[-ncols:] + a.gain          # a backlog can exceed the window
        buf = np.roll(buf, -len(new), axis=0)
        buf[-len(new):] = new
        im.setImage(buf, autoLevels=False)
        now = new[-1]
        hold = np.maximum(hold - a.decay * len(new) * group * nfft / rate, now)
        now_line.setData(fdisp, now)
        hold_line.setData(fdisp, hold)
        t = time.perf_counter()
        dt, clock[0] = t - clock[0], t
        clock[1] = 0.9 * clock[1] + 0.1 * dt if clock[1] else dt
        readout.setText(f"loudest {fdisp[lo + now[lo:].argmax()]:.2f} kHz "
                        f"@ {now[lo:].max():.0f} dBFS &nbsp; {1/clock[1]:.0f} fps")

    signal.signal(signal.SIGINT, signal.SIG_DFL)      # let Ctrl+C kill the Qt loop
    timer = pg.QtCore.QTimer()
    timer.timeout.connect(update)
    try:
        stream = sd.InputStream(device=dev, channels=1, samplerate=rate,
                                latency="low", blocksize=nfft, callback=cb,
                                extra_settings=extra)
    except sd.PortAudioError as e:
        sys.exit(f"{e}\nExclusive mode only accepts this device's native rate "
                 f"({best_rate(dev, extra)} Hz); drop --rate, or add --shared.")
    with stream as st:
        print(f"{'exclusive' if extra else 'shared'} mode, "
              f"{st.latency*1000:.0f} ms input latency")
        timer.start(int(1000 / a.fps))
        pg.exec()


if __name__ == "__main__":
    main()
