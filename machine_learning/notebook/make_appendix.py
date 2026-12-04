#recordings.csv (AI-LAB inventory, ~/claude_tmp/inventory.py) -> appendix_data.tex for the report.
#python make_appendix.py recordings.csv appendix_data.tex
import csv
import sys
from collections import OrderedDict

src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
tt = lambda s: r"\texttt{" + s.replace("_", r"\_") + "}"
num = lambda x, f="{:.1f}": "--" if x in ("nan", "") else f.format(float(x))
natural = lambda s: [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in s.replace("_", " ").split()]  #walk_2 < walk_10
big = lambda n: f"{n:,}".replace(",", "{,}")  #12{,}345: thousands separator without a following space in maths

CAMPAIGNS = OrderedDict([
    ("data_collection_run_building_A1", ("2026-11-12", "Building A1, four series of positions (\\texttt{standing\\_still\\_<series>\\_<n>}). Rig standing still, cone mode.",
                                         "No")),
    ("my_bags", ("2026-11-13", "Obstacle room with 2 or 3 obstacles (\\texttt{with2obstecle}, \\texttt{with3obstecle}, "
                 "\\texttt{10\\_1}); robot walking in the same room (\\texttt{movement}); a cluttered room "
                 "(\\texttt{clutteredRoom}).", "No")),
    ("rosbags_2026-11-19", ("2026-11-19", "Rooms with 1--5 placed objects (\\texttt{clean<k>obj\\_<series>\\_<n>}), "
                            "standing and walking; one hallway (\\texttt{moving\\_hallway\\_4}).", "Yes")),
    ("data_30_11_2026", ("2026-11-30", "Spot walking continuously to and through the library "
                         "(\\texttt{continuous\\_<n>\\_<k>}). Seconds with glass in view removed.", "Yes")),
])
campaign = lambda r: r["folder"].split("/")[0]
split_order = {"train": 0, "val": 1, "test": 2}
split_name = {"train": "Train", "val": "Validation", "test": "Test"}

L = []
w = L.append
w(r"""%Appendix: recordings and training data. Generated from machine_learning/notebook/recordings.csv.
%Needs \usepackage{booktabs,longtable} in the preamble.
\section{Recordings and training data}\label{app:data}

All data were recorded as ROS~2 bags on the echolocation rig: seven AudioMoth microphones at 384~kHz on a ring
around a central speaker that chirps at 10~Hz, an RPLidar~S3 2D LiDAR as ground truth, a temperature sensor and,
where available, Spot's odometry (\texttt{/odom}). One bag is one recording. Each recording is converted to one
\emph{session} (one 50~ms audio window per chirp, with the LiDAR scan and odometry closest in time) and then to
one \emph{processed} file of network inputs and labels (data version \texttt{v6}). In total the data set holds
""")
total_p = sum(int(r["pings"]) for r in rows)
total_s = sum(int(r["duration_s"]) for r in rows)
total_m = sum(float(r["path_m"]) for r in rows if r["path_m"] != "nan")
w(f"{len(rows)} recordings, {big(total_p)} pings ({total_s / 3600:.1f}~h) and {total_m / 1000:.1f}~km of walking.\n\n")

#table 1: campaigns
w(r"""\begin{table}[htbp]
\centering\small
\caption{Recording campaigns. Folder = folder of the bags in the data set.}\label{tab:campaigns}
\begin{tabular}{@{}p{3.6cm}lp{6.2cm}crr@{}}
\toprule
Folder & Date & Content & Odometry & Bags & Pings \\
\midrule
""")
for c, (date, text, odom) in CAMPAIGNS.items():
    rs = [r for r in rows if campaign(r) == c]
    w(f"{tt(c)} & {date} & {text} & {odom} & {len(rs)} & {big(sum(int(r['pings']) for r in rs))} \\\\\n")
w(r"""\bottomrule
\end{tabular}
\end{table}

""")

#table 2: per location
w(r"""The data are split by location, never by time: pings 0.1~s apart are near-duplicates, so a random split would
leak. A location is a room or, for the library walks, one whole walk; all recordings of a location go to the
same split. The validation set picks the best training epoch, so its scores are slightly optimistic; the test
locations are used only for the final scores. \texttt{cluttered\_room} is a room never seen in training,
\texttt{walk\_11} a whole walk held out as test, and \texttt{walk\_14} joins validation so that epoch selection
also sees a walking robot. The walks cover the same building, so the held-out walks can pass places that
training walks also passed.
Table~\ref{tab:locations} summarises the locations, Table~\ref{tab:recordings} lists every recording.

\begin{table}[htbp]
\centering\small
\caption{Locations and split. Path = distance walked according to the odometry. Obstacle = share of labelled
directions with a LiDAR return within 5~m; $<$1~m = share of those closer than 1~m; median = median distance of
the labelled obstacles. Shares are over all pings of the location.}\label{tab:locations}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
Location & Split & Rec. & Pings & Min & Path (m) & Obstacle (\%) & $<$1~m (\%) & Median (m) \\
\midrule
""")
locs = OrderedDict()
for r in sorted(rows, key=lambda r: (split_order[r["split"]], natural(r["location"]))):
    locs.setdefault(r["location"], []).append(r)
current = None
for loc, rs in locs.items():
    if current is not None and rs[0]["split"] != current:
        w("\\midrule\n")
    current = rs[0]["split"]
    p = [int(r["pings"]) for r in rs]
    wavg = lambda k: sum(float(r[k]) * int(r["pings"]) for r in rs) / sum(p)
    path = sum(float(r["path_m"]) for r in rs if r["path_m"] != "nan")
    has_odom = any(r["path_m"] != "nan" for r in rs)
    w(f"{tt(loc)} & {split_name[current]} & {len(rs)} & {big(sum(p))} & {sum(int(r['duration_s']) for r in rs) / 60:.1f} & "
      + (f"{path:.0f}" if has_odom else "--")
      + f" & {wavg('obstacle_pct'):.0f} & {wavg('near_pct'):.0f} & {wavg('median_range_m'):.2f} \\\\\n")
w("\\midrule\n")
for s in ("train", "val", "test"):
    rs = [r for r in rows if r["split"] == s]
    p = sum(int(r["pings"]) for r in rs)
    path = sum(float(r["path_m"]) for r in rs if r["path_m"] != "nan")
    w(f"\\textbf{{{split_name[s]} total}} & & {len(rs)} & {big(p)} & {sum(int(r['duration_s']) for r in rs) / 60:.1f} & {path:.0f} & & & \\\\\n")
w(r"""\bottomrule
\end{tabular}
\end{table}

""")

#table 3: every recording
w(r"""\begingroup\scriptsize\setlength{\tabcolsep}{3pt}
\begin{longtable}{@{}llrrrrrrrrr@{}}
\caption{All recordings. Bag = ROS~2 bag name. Dur. = time from the first to the last kept ping (seconds with
glass removed make it longer than pings/10). T = mean temperature. Path and turn = distance walked and total
rotation from the odometry (-- = no odometry). Aug. = augmented copies used in training.}\label{tab:recordings}\\
\toprule
Bag & Location & Split & Pings & Dur.\ (s) & T ($^\circ$C) & Path (m) & Turn ($^\circ$) & Obst.\ (\%) & $<$1~m (\%) & Aug. \\
\midrule
\endfirsthead
\toprule
Bag & Location & Split & Pings & Dur.\ (s) & T ($^\circ$C) & Path (m) & Turn ($^\circ$) & Obst.\ (\%) & $<$1~m (\%) & Aug. \\
\midrule
\endhead
\bottomrule
\endfoot
""")
first = True
for c in CAMPAIGNS:
    rs = sorted((r for r in rows if campaign(r) == c), key=lambda r: natural(r["session"]))
    if not first:
        w("\\midrule\n")
    first = False
    w(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{tt(c)}}}}} \\\\\n")
    for r in rs:
        w(f"{tt(r['session'])} & {tt(r['location'])} & {split_name[r['split']]} & {r['pings']} & {r['duration_s']} & "
          f"{num(r['temp_c'])} & {num(r['path_m'])} & {num(r['turn_deg'], '{:.0f}')} & {num(r['obstacle_pct'], '{:.0f}')} & "
          f"{num(r['near_pct'], '{:.0f}')} & {r['aug']} \\\\\n")
w(r"""\end{longtable}
\endgroup

""")

#processing
w(r"""\subsection*{Processing and labels}
\begin{itemize}
\item \textbf{Pings.} One 50~ms window per chirp (19\,200 samples per microphone), starting 2~ms before the direct
chirp. A ping is dropped when no LiDAR scan lies within 60~ms of it, and in the walks when it is within 1~s of a
second marked as having glass in view (glass is invisible to the LiDAR but not to sound, so the label would be wrong).
\item \textbf{Network input.} Delay-and-sum image of 64 directions (5.625$^\circ$ apart, all round) by 512 range bins
(0.15--5~m, 9.5~mm each), log scale, speed of sound from the measured temperature (20~$^\circ$C when missing).
The network sees the current ping and the three before it.
\item \textbf{Label.} Per direction the nearest LiDAR return inside the direction's 5.625$^\circ$ sector, as a range
bin, or ``nothing'' when there is no return within 5~m. A direction is left out of the loss and the scores
(masked) when the LiDAR sees something closer than 0.35~m (parts of the rig) or when more than 80\% of its LiDAR
beams return nothing (the LiDAR cannot see there).
\item \textbf{Augmentation} (training only). Two extra copies of every training recording, made from the raw audio:
per-microphone gain (log-normal, $\sigma$ = 0.35, about $\pm$3~dB), one random microphone zeroed with probability
0.3, $\pm$2 samples of jitter on each microphone's direct-chirp position, and a temperature error ($\sigma$ = 2~$^\circ$C).
During training each image also gets a random gain, pixel noise and a random rotation (rolling the 64 directions).
\end{itemize}

\subsection*{Recordings not used for training}
\begin{itemize}
\item \texttt{smoke\_20261203\_1} (2026-12-03, 685~s, Spot in a room with smoke, with \texttt{/odom} and the
live echo-scan output recorded). Not processed yet.
\item Older recordings with the forward-facing speaker (forward mode) and the early anechoic-room recordings
(1~Hz chirps). They are not part of data version \texttt{v6}.
\end{itemize}
""")
open(out, "w", encoding="utf-8").write("".join(L))
print("wrote", out)
