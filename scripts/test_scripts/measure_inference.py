#!/usr/bin/env python3
#How much RAM (GB) and time (ms) one echo scan takes, measured on the code the robot runs (p7_echo_scan EchoScanner).
#Run in the container, on the Jetson for the real numbers. Stop the live echo_scan node first, it uses the same GPU.
#  python3 scripts/test_scripts/measure_inference.py                    made-up pings, no bag or mics needed
#  python3 scripts/test_scripts/measure_inference.py --bag <bag folder> real recording (pip install rosbags)
#Audio is fed at recording speed, as live: the Jetson lowers its clocks between pings, so --fast can look too good.
#Not included: ROS itself (rclpy, message passing) and the 50 ms of listening before a ping can be processed.
import argparse
import os
import platform
import sys
import threading
import time

#Only the standard library up here: the RAM baseline is taken before numpy and onnxruntime are loaded
REPO = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(REPO, "echo_core")):  #go up to the repo root, so the script can be moved around in it
    if REPO == os.path.dirname(REPO):
        raise SystemExit("Repo root not found: keep this script somewhere inside the repo")
    REPO = os.path.dirname(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, "src", "p7_echo_scan")]
GB = 1e9
BLOCK = 4096  #samples per mic in one /recordings message
SKIP_SCANS = 10  #first scans are slower (GPU and caches warm up), reported apart


def proc_bytes(path, key):
    with open(path) as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(key)


class SystemRam(threading.Thread):
    #Lowest MemAvailable seen. Jetson: CPU and GPU share the RAM, and GPU buffers may not count in the process's RSS.
    def __init__(self):
        super().__init__(daemon=True)
        self.start_bytes = self.lowest = proc_bytes("/proc/meminfo", "MemAvailable")

    def run(self):
        while True:
            self.lowest = min(self.lowest, proc_bytes("/proc/meminfo", "MemAvailable"))
            time.sleep(0.05)

    def used(self):
        return self.start_bytes - proc_bytes("/proc/meminfo", "MemAvailable")

    def peak(self):
        return self.start_bytes - self.lowest


def made_up_messages():
    #Endless /recordings messages: a chirp every 0.1 s on all mics, one echo at about 2 m, noise
    import numpy as np
    from echo_core import config
    from echo_core.frontend import TEMPLATE
    period = config.SAMPLE_RATE_HZ // 10
    chirp = TEMPLATE / np.abs(TEMPLATE).max()
    loop = np.random.default_rng(0).normal(0, 20, (config.N_MICS, period))
    for mic in range(config.N_MICS):
        for start, level in ((5000 + 10 * mic, 8000), (9500 + 10 * mic, 400)):
            loop[mic, start:start + len(chirp)] += level * chirp
    loop = loop.astype(np.int16)
    first = 0
    while True:
        data = loop[:, np.arange(first, first + BLOCK) % period]
        yield [first] * config.N_MICS, list(data), first / config.SAMPLE_RATE_HZ
        first += BLOCK


def main():
    parser = argparse.ArgumentParser(description="RAM and time of one echo scan.")
    parser.add_argument("--model-dir", default=os.path.join(REPO, "models", "echo_unet"))
    parser.add_argument("--bag", help="replay this bag instead of made-up pings")
    parser.add_argument("--scans", type=int, default=300, help="scans to measure (10 per second)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of the network, as the node's parameter")
    parser.add_argument("--fast", action="store_true", help="do not wait between audio blocks")
    parser.add_argument("--out", help="also save the numbers as this .json file")
    args = parser.parse_args()
    if args.scans < 1:
        parser.error("--scans must be at least 1")

    ram = SystemRam()
    ram.start()
    t0 = time.perf_counter()
    import numpy as np
    from p7_echo_scan import scanner as scanner_module
    t1 = time.perf_counter()
    scanner = scanner_module.EchoScanner(args.model_dir, args.threads)
    t2 = time.perf_counter()
    load_rss, load_system = proc_bytes("/proc/self/status", "VmRSS"), ram.used()

    #Time the parts inside scan() without touching the scanner code
    spent = {}

    def timed(name, function):
        def wrapper(*a, **k):
            start = time.perf_counter()
            result = function(*a, **k)
            spent[name] = spent.get(name, 0.0) + time.perf_counter() - start
            return result
        return wrapper

    class Net:
        run = staticmethod(timed("network", scanner.net.run))

    scanner.net = Net()
    scanner_module.ping_to_image = timed("image", scanner_module.ping_to_image)
    add, next_chirp = timed("chirp", scanner.add), timed("chirp", scanner.next_chirp)
    sync, direct_of = timed("sync", scanner.sync), timed("sync", scanner.direct)
    scan = timed("scan", scanner.scan)

    if args.bag:
        from p7_echo_scan.replay_bag import messages
        source = messages(args.bag)
    else:
        source = made_up_messages()
    print(f"Measuring {args.scans} scans ...", flush=True)
    rows, cpu_start, wall_start, first_stamp = [], None, None, None
    for first, data, stamp in source:
        if not args.fast:  #wait until this block would have arrived
            if first_stamp is None:
                first_stamp, feed_start = stamp, time.perf_counter()
            time.sleep(max(0.0, feed_start + stamp - first_stamp - time.perf_counter()))
        add(first, data, stamp)
        while (chirp := next_chirp()) is not None:
            ping = sync(chirp)
            direct = direct_of()
            if direct is not None:
                scan(ping, direct, 20.0)
                rows.append(dict(spent))
                if len(rows) == SKIP_SCANS:
                    cpu_start, wall_start = time.process_time(), time.perf_counter()
            spent.clear()
        if len(rows) >= SKIP_SCANS + args.scans:
            break
    if len(rows) <= SKIP_SCANS:
        raise SystemExit(f"Only {len(rows)} scans, need more than {SKIP_SCANS}: the bag is too short or has no chirps")
    cores = (time.process_time() - cpu_start) / (time.perf_counter() - wall_start)
    run_rss, run_system = proc_bytes("/proc/self/status", "VmRSS"), ram.used()

    ms = {k: 1000 * np.array([r[k] for r in rows]) for k in ("chirp", "sync", "image", "network", "scan")}
    ms["post"] = ms["scan"] - ms["image"] - ms["network"]
    ms["total"] = ms["chirp"] + ms["sync"] + ms["scan"]

    print(f"\nMachine   {platform.node()} ({platform.machine()}), onnxruntime {scanner_module.onnxruntime.__version__}")
    print(f"Network   {os.path.abspath(args.model_dir)} on {scanner.device}")
    if scanner.device == "CPUExecutionProvider":
        print("          NOTE: no GPU in use, these are not the robot's numbers")
    print(f"Input     {args.bag or 'made-up pings'}, {'as fast as possible' if args.fast else 'recording speed'}")

    print("\nRAM (GB), Python + onnxruntime + model    now     peak")
    print(f"  this process (RSS), after loading    {load_rss / GB:6.2f}")
    print(f"  this process (RSS), while scanning   {run_rss / GB:6.2f}   {proc_bytes('/proc/self/status', 'VmHWM') / GB:6.2f}")
    print(f"  whole system, after loading          {load_system / GB:6.2f}")
    print(f"  whole system, while scanning         {run_system / GB:6.2f}   {ram.peak() / GB:6.2f}")
    print("  Whole system = drop in free RAM since the start. Includes GPU memory on the Jetson, but also")
    print("  anything other programs did meanwhile. On the Jetson, use this one with nothing else starting or stopping.")

    print("\nStart-up, once (s)")
    print(f"  load libraries {t1 - t0:.2f}, load model {t2 - t1:.2f} (TensorRT builds its engine the first time, then caches it)")
    print(f"  first scan {ms['total'][0] / 1000:.3f}")

    print(f"\nTime per scan (ms), {len(rows) - SKIP_SCANS} scans       median     mean      95%      max")
    for key, name in (("chirp", "buffer audio, find chirp"), ("sync", "sync mics"), ("image", "audio -> image"),
                      ("network", "network (onnxruntime)"), ("post", "logits -> scan"), ("total", "TOTAL")):
        v = ms[key][SKIP_SCANS:]
        print(f"  {name:<30} {np.median(v):8.1f} {v.mean():8.1f} {np.percentile(v, 95):8.1f} {v.max():8.1f}")
    total = ms["total"][SKIP_SCANS:]
    print(f"  Scans over the 100 ms a 10 Hz chirp allows: {(total > 100).sum()} of {len(total)}")
    print(f"  CPU use: {cores:.2f} cores on average")
    if args.out:
        import json
        with open(args.out, "w") as f:
            json.dump({"machine": platform.machine(), "device": scanner.device, "bag": args.bag, "scans": len(total),
                       "ram_process_peak_gb": proc_bytes("/proc/self/status", "VmHWM") / GB, "ram_system_peak_gb": ram.peak() / GB,
                       "load_model_s": t2 - t1, "first_scan_ms": float(ms["total"][0]), "scans_over_100_ms": int((total > 100).sum()),
                       "cpu_cores": cores,
                       "ms": {k: {"median": float(np.median(v[SKIP_SCANS:])), "p95": float(np.percentile(v[SKIP_SCANS:], 95)),
                                  "max": float(v[SKIP_SCANS:].max())} for k, v in ms.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
