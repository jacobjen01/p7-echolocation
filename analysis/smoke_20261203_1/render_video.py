#Top-view video of a bag, styled like Foxglove: LiDAR /scan (left) next to the echo scan /echo_scan over /echo_map
#(right), both following the robot.
#Needs: pip install mcap mcap-ros2-support, ffmpeg on PATH.
#Usage: python render_video.py <bag folder> <out.mp4> [speed] [max seconds]
import glob, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

BAG, OUT = sys.argv[1], sys.argv[2]
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
MAX_S = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
STEP_S = 0.1  #bag time per frame
HALF_M = 4.0  #view is +-HALF_M around the robot
#topic, frame, colour, title, point size, decay s (0 = latest scan only), draw echo map
PANELS = [("/scan", "laser", "#34c759", "LiDAR  (/scan)", 5, 0.0, False),
          ("/echo_scan", "mic_array", "#ff3b30", "Echolocation  (/echo_scan, walkval32)", 30, 1.0, True)]
BG, GRID, INK = "#15161a", "#2c2e35", "#e8e8ea"

def yaw(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

#Read everything except audio and IMU
odom, maps, temp, static = [], [], [], {}
scans = {p[0]: [] for p in PANELS}
files = sorted(glob.glob(f"{BAG}/*.mcap"), key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
for f in files:
    print("reading", f, flush=True)
    with open(f, "rb") as fh:
        for _, ch, msg, m in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages(
                topics=["/odom", "/echo_map", "/temperature", "/tf_static", *scans]):
            t = msg.log_time * 1e-9
            if ch.topic == "/odom":
                p = m.pose.pose
                odom.append((t, p.position.x, p.position.y, yaw(p.orientation)))
            elif ch.topic in scans:
                r = np.array(m.ranges, dtype=np.float32)
                r[~(r > m.range_min)] = np.nan  #also drops inf and nan
                scans[ch.topic].append((t, m.angle_min, m.angle_increment, r))
            elif ch.topic == "/echo_map":
                i = m.info
                g = np.array(m.data, dtype=np.int8).reshape(i.height, i.width)
                maps.append((t, g, i.origin.position.x, i.origin.position.y, i.resolution))
            elif ch.topic == "/temperature":
                temp.append((t, m.temperature))
            else:
                for x in m.transforms:
                    static[x.child_frame_id] = (x.header.frame_id, x.transform.translation.x, x.transform.translation.y, yaw(x.transform.rotation))

def mount(frame):
    #body -> frame from the static tree (2D)
    chain = []
    while frame != "body":
        parent, *xyw = static[frame]
        chain.insert(0, xyw)
        frame = parent
    mx, my, mw = 0.0, 0.0, 0.0
    for x, y, w in chain:
        mx, my, mw = mx + x * np.cos(mw) - y * np.sin(mw), my + x * np.sin(mw) + y * np.cos(mw), mw + w
    return mx, my, mw

odom = np.array(odom)
ot, ow = odom[:, 0], np.unwrap(odom[:, 3])
def pose(frame, t):
    #odom -> frame at time t
    mx, my, mw = mount(frame)
    x, y, w = np.interp(t, ot, odom[:, 1]), np.interp(t, ot, odom[:, 2]), np.interp(t, ot, ow)
    return x + mx * np.cos(w) - my * np.sin(w), y + mx * np.sin(w) + my * np.cos(w), w + mw

def points(frame, rows):
    #scans as odom points (t, x, y)
    out = []
    for t, a0, da, r in rows:
        ok = np.flatnonzero(np.isfinite(r))
        x, y, w = pose(frame, t)
        a = a0 + da * ok + w
        out.append(np.column_stack([np.full(len(ok), t), x + r[ok] * np.cos(a), y + r[ok] * np.sin(a)]))
    return np.concatenate(out)

pts = {p[0]: points(p[1], scans[p[0]]) for p in PANELS}
scan_t = {k: np.array([s[0] for s in v]) for k, v in scans.items()}
for k in pts:
    print(k, len(scans[k]), "scans,", len(pts[k]), "points")

t0 = max(ot[0], maps[0][0])
t1 = min(ot[-1], t0 + MAX_S)
map_t = np.array([m[0] for m in maps])
temp = np.array(temp)

#Figure: two square panels, header and footer
W, H, DPI = 1920, 1080, 100
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
head = fig.text(0.5, 0.955, "", color=INK, ha="center", fontsize=17)
fig.text(0.5, 0.02, "Room filled with smoke  ·  grid 1 m  ·  blue = robot (sensor tower)  ·  white line = path  ·  "
         "grey = echo occupancy map  ·  echo points fade over 1 s", color="#9a9aa0", ha="center", fontsize=12)
cmap = matplotlib.colors.ListedColormap(["#00000000", "#30333b", "#d8d8dc"])
axes = []
for i, (k, frame, col, title, size, decay, draw_map) in enumerate(PANELS):
    ax = fig.add_axes([0.03 + i * 0.49, 0.07, 0.45, 0.83], facecolor=BG)
    ax.set_title(title, color=col, fontsize=16)
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
    img = ax.imshow(np.zeros((2, 2)), cmap=cmap, vmin=0, vmax=2, origin="lower", interpolation="nearest", zorder=1,
                    visible=draw_map)
    path, = ax.plot([], [], color="white", lw=1, alpha=0.5, zorder=2)
    sc = ax.scatter([], [], s=size, color=col, zorder=3, edgecolors="none")
    bot, = ax.plot([], [], color="#5ac8fa", lw=3, zorder=4, solid_capstyle="round")
    axes.append((ax, img, path, sc, bot, k, col, decay))

ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
                       "-r", f"{SPEED / STEP_S:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", OUT],
                      stdin=subprocess.PIPE)
frames = np.arange(t0, t1, STEP_S)
for n, t in enumerate(frames):
    x, y, w = pose("mic_array", t)
    g = maps[max(np.searchsorted(map_t, t) - 1, 0)]
    grid = np.where(g[1] < 0, 0, np.where(g[1] > 50, 2, 1))
    ext = (g[2], g[2] + g[1].shape[1] * g[4], g[3], g[3] + g[1].shape[0] * g[4])
    trail = odom[ot <= t]
    T = temp[max(np.searchsorted(temp[:, 0], t) - 1, 0), 1]
    head.set_text(f"smoke_20261203_1      t = {t - frames[0]:5.1f} s      {T:.1f} °C      ({SPEED:g}× speed)")
    for ax, img, path, sc, bot, k, col, decay in axes:
        P = pts[k]
        if decay:
            rec = P[(P[:, 0] <= t) & (P[:, 0] > t - decay)]
            alpha = 1 - (t - rec[:, 0]) / decay
        else:
            last = scan_t[k][max(np.searchsorted(scan_t[k], t) - 1, 0)]
            rec = P[P[:, 0] == last]
            alpha = np.ones(len(rec))
        img.set_data(grid)
        img.set_extent(ext)
        path.set_data(trail[:, 1], trail[:, 2])
        sc.set_offsets(rec[:, 1:] if len(rec) else np.empty((0, 2)))
        sc.set_facecolors([(*matplotlib.colors.to_rgb(col), a) for a in alpha])
        bot.set_data([x - 0.15 * np.cos(w), x + 0.3 * np.cos(w)], [y - 0.15 * np.sin(w), y + 0.3 * np.sin(w)])
        ax.set_xlim(x - HALF_M, x + HALF_M)
        ax.set_ylim(y - HALF_M, y + HALF_M)
        ax.set_xticks(np.arange(np.ceil(x - HALF_M), x + HALF_M))
        ax.set_yticks(np.arange(np.ceil(y - HALF_M), y + HALF_M))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, color=GRID, lw=0.6)
    fig.canvas.draw()
    ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
    if n % 500 == 0:
        print(f"frame {n}/{len(frames)}", flush=True)
ff.stdin.close()
ff.wait()
print("wrote", OUT)
