#Live echo scan without ROS: /recordings blocks in, one scan (64 directions: range, sigma) per ping out.
#Same steps as the training data (machine_learning steps 1-2), but one ping at a time:
#1. glue each mic's blocks into one stream (first_sample places them), 2. find the chirp in the summed matched filter,
#3. cut a 50 ms window, 4. sync over the last HISTORY pings (echo_core sync_session), 5. echo_core ping_to_image,
#6. U-Net (ONNX) on the last N_PINGS_STACKED images, 7. probabilities -> range + sigma (as echo_ml/postprocess.py).
#No ROS here, so a bag can be replayed through it for testing (replay_bag.py).
import collections
import hashlib
import json
import os

import numpy as np
import onnxruntime
from echo_core import config
from echo_core.frontend import (RANGES_M, TEMPLATE, direct_templates, find_direct, matched_filter, motion_compensate,
                                ping_to_image, sync_session)

FS = config.SAMPLE_RATE_HZ
#Same values as machine_learning/config.py, which the training data was cut with
PRE_CHIRP_S = 0.002  #ping window starts this long before the chirp
CHIRP_JITTER_S = 0.005  #search this far around the expected chirp time
CHIRP_DETECT_DB = 20.0  #chirp = summed matched filter this far above its median
CHIRP_RATE_HZ = 10.0  #start value, refined from the chirps found
BUFFER_S = 4.0  #audio kept per mic; shifted in 1 s steps, not on every block (copying it costs ~3 ms on the Orin)
HISTORY = 100  #pings the sync looks back over (offline: the whole session)
FIRST_TEMPLATES = 30  #pings before the first per-mic templates; no scans before that (training used per-mic templates)
TEMPLATES_EVERY = 100  #pings between template refreshes
UNTRAINED_DEG = (140.0, 158.0)  #the rig's poles hide these directions from the LiDAR: never labelled, never trained -> NaN
HEAD = round(config.DIRECT_SEARCH_S * FS) + len(TEMPLATE) + round(config.DIRECT_TEMPLATE_EXTRA_S * FS)  #direct chirp part


class EchoScanner:

    def __init__(self, model_dir, threads=4):
        with open(os.path.join(model_dir, "echo_unet.json")) as f:
            self.settings = json.load(f)
        stale = [k for k, v in self.settings.items() if hasattr(config, k) and getattr(config, k) != v]
        if stale:  #the image must be made exactly as in training
            raise ValueError(f"model grid differs from echo_core/config.py in {stale}: export a model made with this echo_core")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads  #CPU fallback only
        #TensorRT if onnxruntime finds it (Orin, 64-ch net: 29 ms instead of 55 ms on CUDA), else CUDA, else CPU.
        #fp32 with TF32 off (NVIDIA_TF32_OVERRIDE also covers the TensorRT build): same numbers as training.
        #The first start per model builds the TensorRT engine (~40 s) into model_dir/trt_cache_<model hash>.
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        onnx_path = os.path.join(model_dir, "echo_unet.onnx")
        with open(onnx_path, "rb") as f:
            cache = os.path.join(model_dir, "trt_cache_" + hashlib.md5(f.read()).hexdigest()[:12])
        trt = {"trt_fp16_enable": False, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache}
        self.net = onnxruntime.InferenceSession(onnx_path, options, providers=[
            ("TensorrtExecutionProvider", trt), ("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"])
        self.device = self.net.get_providers()[0]
        directions = self.settings["DIRECTION_MIN_DEG"] + self.settings["DIRECTION_STEP_DEG"] * np.arange(self.settings["N_DIRECTIONS"])
        self.untrained = (directions >= UNTRAINED_DEG[0]) & (directions <= UNTRAINED_DEG[1])  #(64,)
        self.window = round(config.PING_WINDOW_S * FS)
        self.before = round(PRE_CHIRP_S * FS)
        self.buffer = np.zeros((config.N_MICS, round(BUFFER_S * FS)), dtype=np.int16)
        self.base = 0  #stream sample at buffer[:, 0]
        self.first0 = None  #each mic's first_sample at the start; stream sample = first_sample - first0
        self.complete = 0  #every mic has audio up to this stream sample
        self.clock = None  #(stream sample, ROS time s) of the newest block, to stamp chirps
        self.chirp = None  #stream sample of the last chirp
        self.period = round(FS / CHIRP_RATE_HZ)
        self.heads, self.found = collections.deque(maxlen=HISTORY), collections.deque(maxlen=HISTORY)
        self.templates = None
        self.pings = 0
        #MOTION (machine_learning config): 1 = older pings moved into the newest ping's frame with /odom,
        #2 = raw stack + moved older pings (N_PINGS_STACKED then counts input images: 2 x pings - 1)
        self.motion = self.settings.get("MOTION", 0)
        n = self.settings["N_PINGS_STACKED"]
        n = (n + 1) // 2 if self.motion == 2 else n
        self.images, self.poses = collections.deque(maxlen=n), collections.deque(maxlen=n)
        self.odom = collections.deque(maxlen=100)  #(time s, x m, y m, yaw rad) of /odom, 5 s at 20 Hz

    def add(self, first_samples, data, stamp_s):
        #One /recordings message: first_sample [7], data 7 x int16 [n], header stamp (s, taken at the block's start)
        first = np.asarray(first_samples, dtype=np.int64)
        if self.first0 is None:
            self.first0 = first
        pos = first - self.first0
        end = max(p + len(d) for p, d in zip(pos, data))
        shift = end - (self.base + self.buffer.shape[1])
        if shift > 0:  #drop the oldest second (or more), keep the rest
            shift = min(max(shift, FS), self.buffer.shape[1])
            self.buffer[:, :-shift] = self.buffer[:, shift:]
            self.buffer[:, -shift:] = 0
            self.base += shift
        for mic, (p, d) in enumerate(zip(pos, data)):
            i = p - self.base
            if i + len(d) > 0:
                d = np.asarray(d, dtype=np.int16)[max(-i, 0):]
                self.buffer[mic, max(i, 0):max(i, 0) + len(d)] = d
        self.complete = min(p + len(d) for p, d in zip(pos, data))
        self.clock = (pos[0], stamp_s)

    def next_chirp(self):
        #Stream sample of the next chirp whose whole window has arrived, else None.
        jitter = round(CHIRP_JITTER_S * FS)
        if self.chirp is not None and self.chirp + self.period - jitter - round(0.01 * FS) < self.base:
            self.chirp = None  #fell behind the buffer: find the chirps again
        if self.chirp is None:  #strongest in the newest 0.2 s
            hi = self.complete - self.window
            lo = hi - 2 * self.period
            if lo - round(0.01 * FS) < self.base:
                return None
        else:
            lo = self.chirp + self.period - jitter
            hi = lo + 2 * jitter
        if self.complete < hi + self.window:
            return None
        noise = round(0.01 * FS)  #the 10 ms before the search count as noise
        seg = self.buffer[:, lo - noise - self.base:hi + len(TEMPLATE) - self.base].astype(np.float64)
        envelope = np.abs(matched_filter(seg - seg.mean(axis=1, keepdims=True))).sum(axis=0)[:hi - lo + noise]
        region = envelope[noise:]
        peak = int(region.argmax())
        if region[peak] < np.median(envelope) * 10 ** (CHIRP_DETECT_DB / 20):
            if self.chirp is not None:
                self.chirp += self.period  #no chirp here (dropped audio): keep the timer going
            return None
        start = lo + int(np.argmax(region[:peak + 1] > region[peak] / 4))  #first rise, not a loud echo after it
        if self.chirp is not None and abs(start - self.chirp - self.period) <= jitter:
            self.period = round(0.9 * self.period + 0.1 * (start - self.chirp))  #follow the trigger timer
        self.chirp = start
        return start

    def sync(self, chirp):
        #Window of this ping [7, n]; its direct chirps join the sync history. Every ping must pass here, in order.
        i = chirp - self.before - self.base
        ping = self.buffer[:, i:i + self.window].copy()
        head = ping[:, :HEAD]
        self.heads.append(head)
        self.found.append(find_direct(head, self.templates))
        self.pings += 1
        if self.pings == FIRST_TEMPLATES or (self.pings > FIRST_TEMPLATES and self.pings % TEMPLATES_EVERY == 0):
            #per-mic templates from the synced history. The first time, find the history's chirps again with them
            #(the shared template picks side peaks). Later templates start where the chirps were found, so the
            #history stays valid: re-finding 100 pings stalled the scans ~1.4 s every 10 s on the Orin.
            heads = np.stack(self.heads)
            first = self.templates is None
            self.templates = direct_templates(heads, sync_session(np.stack(self.found)))
            if first:
                self.found = collections.deque((find_direct(h, self.templates) for h in heads), maxlen=HISTORY)
        return ping

    def direct(self):
        #Synced direct-chirp samples [7] of the newest ping, None while warming up. Only needed for pings that get a scan.
        return None if self.templates is None else sync_session(np.stack(self.found))[-1]

    def pose_at(self, t):
        #/odom pose (x, y, yaw) nearest to time t, as step 1 picks it for training; NaN without /odom
        if not self.odom:
            return np.full(3, np.nan)
        odom = np.array(self.odom)
        return odom[np.abs(odom[:, 0] - t).argmin(), 1:]

    def scan(self, ping, direct, temperature_c, pose=None):
        #-> range_m [64] (inf = nothing, NaN = unsure or untrained direction), sigma_m [64]. pose: pose_at(chirp time), used by motion models only
        self.images.appendleft(ping_to_image(ping, temperature_c, self.templates, direct))
        self.poses.appendleft(np.full(3, np.nan) if pose is None else pose)
        pad = self.images.maxlen - len(self.images)  #start: repeat the oldest, as in training (same pose: no motion)
        stack = np.stack(list(self.images) + [self.images[-1]] * pad).astype(np.float32)
        if self.motion:
            moved = motion_compensate(stack, np.array(list(self.poses) + [self.poses[-1]] * pad))  #unchanged if a pose is NaN
            stack = moved if self.motion == 1 else np.concatenate([stack, moved[1:]])
        logits = self.net.run(None, {"image": stack[None]})[0][0]  #(64, 513)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        n = self.settings["N_RANGE_BINS"]
        nothing = p[:, n] > 0.5  #not argmax: a sure but spread-out obstacle has every bin under 1%
        q = p[:, :n] / np.maximum(p[:, :n].sum(axis=1, keepdims=True), 1e-12)
        mean = q @ RANGES_M
        sigma = np.sqrt((q * (RANGES_M - mean[:, None]) ** 2).sum(axis=1))
        unsure = ~nothing & (sigma > self.settings["SIGMA_REJECT_M"] + self.settings["SIGMA_REJECT_PER_M"] * mean)
        ranges = np.where(nothing, np.inf, RANGES_M[p[:, :n].argmax(axis=1)])
        ranges[unsure | self.untrained] = np.nan
        return ranges, sigma

    def chirp_time(self, chirp):
        return self.clock[1] + (chirp - self.clock[0]) / FS
