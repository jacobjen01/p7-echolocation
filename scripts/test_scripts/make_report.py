#!/usr/bin/env python3
#Results of run_all.py -> one PDF with tables, charts, maps and an explanation of every measure.
#Run in the container, after pip install reportlab:  python3 scripts/test_scripts/make_report.py
#notes.json in the results folder (optional, written by hand) adds what the numbers cannot say:
#{"places": {"1": "office"}, "findings": ["..."], "speed_note": "..."}
import argparse
import datetime
import glob
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ("first echo", "strongest echo", "CFAR")
COLORS = {"network": "#257de0", "first echo": "#f47230", "strongest echo": "#00b894", "CFAR": "#f2a600"}
INK, MUTED, LINE, HEAD = "#191919", "#666666", "#dddddd", "#eef3fa"
WIDTH = A4[0] - 4 * cm

base = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=base["BodyText"], fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=MUTED)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
HCELL = ParagraphStyle("hcell", parent=CELL, fontName="Helvetica-Bold", alignment=TA_CENTER)
H1 = ParagraphStyle("h1", parent=base["Heading1"], fontSize=16, leading=20, textColor=INK, spaceBefore=4, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=base["Heading2"], fontSize=11.5, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2)


def number(value, digits=1, unit=""):
    return "-" if value is None or not np.isfinite(value) else f"{value:.{digits}f}{unit}"


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def table(head, rows, widths, bold=()):
    data = [[Paragraph(h, HCELL) for h in head]]
    data += [[Paragraph(f"<b>{c}</b>" if i in bold else str(c), CELL) if j == 0 else c if isinstance(c, Paragraph) else str(c) for j, c in enumerate(r)]
             for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH / sum(widths) for w in widths], repeatRows=1)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8), ("ALIGN", (1, 1), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HEAD)), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK))]
    style += [("FONTNAME", (0, i + 1), (-1, i + 1), "Helvetica-Bold") for i in bold]
    t.setStyle(TableStyle(style))
    return t


def picture(fig, height):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, WIDTH, height * cm)


def axes(height):
    fig, ax = plt.subplots(figsize=(WIDTH / 72, height / 2.54))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    return fig, ax


def bars(groups, series, ylabel, height, digits=0):
    #groups: x labels; series: {name: values}. Numbers on the bars: the colours alone need not be told apart
    fig, ax = axes(height)
    width = 0.8 / len(series)
    for k, (name, values) in enumerate(series.items()):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
        ax.bar(x, np.nan_to_num(values), width * 0.88, color=COLORS[name], label=name)
        for xi, v in zip(x, values):
            if np.isfinite(v):
                ax.text(xi, v, f"{v:.{digits}f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    return picture(fig, height)


def load(folder):
    results = {}
    for path in sorted(glob.glob(os.path.join(folder, "*_methods.json"))):
        bag = os.path.basename(path)[:-len("_methods.json")]
        tests = {t: os.path.join(folder, f"{bag}_{t}.json") for t in ("methods", "occupancy", "sync", "inference")}
        if all(map(os.path.exists, tests.values())):
            results[bag] = {t: json.load(open(p)) for t, p in tests.items()}
    if not results:
        raise SystemExit(f"No complete results in {folder}: run run_all.py first")
    return results


def occupancy_row(result, tolerance, lo=None, hi=None):
    rows = result["by_distance"] if hi else result["results"]
    return next(r for r in rows if r["tolerance_cells"] == tolerance and r["threshold_pct"] == 50
                and (not hi or (r["from_m"], r["to_m"]) == (lo, hi)))


def pooled(results, bags, tolerance, lo=None, hi=None):
    #All bags' cells together -> TP, FP, TP rate, FP rate
    rows = [occupancy_row(results[b]["occupancy"], tolerance, lo, hi) for b in bags]
    tp, fp, fn, tn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN", "TN"))
    return tp, fp, 100 * tp / max(tp + fn, 1), 100 * fp / max(fp + tn, 1)


def explain():
    p = lambda text: Paragraph(text, BODY)
    terms = [
        ("Echo image", "What the robot makes of one chirp: 64 directions all round (5.6° each) by 512 distances up to 5 m. Bright = strong echo. "
                       "Every method in this report gets the same image."),
        ("Network", "The machine-learning model. It looks at the last 4 echo images and says, per direction, how far the nearest obstacle is. "
                    "It may also say nothing when it is unsure or sees no obstacle."),
        ("LiDAR", "A laser scanner on the robot, used as the right answer. It is not perfect: it looks through glass, which sound does not, "
                  "and only sees one height, while sound also bounces off things above and below."),
        ("Hit", "A reported distance close enough to the LiDAR: within 10 cm plus 5 cm per metre (so 15 cm at 1 m, 25 cm at 3 m)."),
    ]
    story = [Paragraph("2. What the words mean", H1), Paragraph("The basics", H2)]
    story += [p(f"<b>{a}.</b> {b}") for a, b in terms]
    story += [
        Paragraph("Network score", H2),
        p("One number for how good the scans are: <b>score = hits / (obstacles + reports - hits)</b>. 100% means every obstacle was found at the right "
          "distance and nothing else was reported. It drops both when obstacles are missed and when wrong things are reported, so a method cannot win by "
          "staying silent or by guessing everywhere."),
        p("<i>Example:</i> 40 directions have an obstacle. The network reports 20 distances, 12 of them right. "
          "Score = 12 / (40 + 20 - 12) = <b>25%</b>. It found 12 of 40 (30%) and was right in 12 of 20 (60%). "
          "The score is always lower than both, so 25% does <b>not</b> mean \"right 25% of the time\"."),
        p("The classical methods get a score in exactly the same way. \"Network score\" is simply that score for the network."),
        Paragraph("The parts behind the score", H2),
        p("<b>Found</b> (recall): share of all obstacle directions reported at the right distance. High = few misses."),
        p("<b>Precision</b>: share of the reports that are right. High = when it says something, you can trust it."),
        p("<b>Wrong reports per scan</b>: how many of the 64 directions get a wrong distance in one scan, on average."),
        p("<b>Wrong directions</b>: share of directions that are wrong in any way: missed, wrong distance, or something reported where there is nothing."),
        p("<b>Range error</b>: distance between report and LiDAR in cm. Compared only where both methods report something; otherwise the one that "
          "stays silent in difficult places would look better."),
        Paragraph("Classical methods", H2),
        p("<b>First echo</b>: the nearest distance louder than a threshold. <b>Strongest echo</b>: the loudest distance. <b>CFAR</b>: the nearest distance "
          "that stands out from its surroundings, the usual detector in radar. <b>Tuned</b>: settings chosen on the bags from the <i>other</i> places, as in "
          "real use. <b>Best case</b>: settings chosen on the test bag itself, better than possible in real use."),
        Paragraph("Percent and percentage points", H2),
        p("From 80% wrong to 72% wrong is 8 percentage <i>points</i>, but 10 <i>percent</i> lower (8 of 80). \"X% lower error\" in this report is always the second kind."),
        Paragraph("Occupancy map", H2),
        p("A floor map of 10 x 10 cm cells, built from all scans of a bag while the robot's odometry says where it was. Each cell is compared with a map made from the LiDAR:"),
        table(["", "LiDAR: occupied", "LiDAR: free"],
              [["Echo map: occupied", "true positive (TP)", "false positive (FP)"], ["Echo map: not occupied", "missed (FN)", "true negative (TN)"]], [2, 2, 2]),
        Spacer(1, 6),
        p("<b>TP rate</b> = share of the LiDAR's occupied cells that the echo map found (high is good). <b>FP rate</b> = share of the LiDAR's free cells that the echo map "
          "wrongly filled (low is good). <b>One cell off allowed</b>: a wall drawn 10 cm beside its real place still counts. A 5.6° beam is 40 cm wide at 4 m, so exact "
          "cells are a very strict test."),
        p("<b>Within N m</b>: only cells the LiDAR saw from at most N m away."),
        Paragraph("Microphone sync", H2),
        p("The 7 USB microphones do not record in step, so the software lines them up at every chirp. The requirement: afterwards no two may be more than "
          "<b>one sample</b> apart (1 sample = 2.6 millionths of a second = 0.9 mm of sound). The <b>live</b> sync runs on the robot, the <b>offline</b> sync prepares training data "
          "and may look at the whole recording."),
        p("The test measures the chirp's arrival again, more finely. It has a small error of its own (about 0.2 samples), so even a perfect sync would not reach 100%. "
          "<b>PASS</b> means: about as good as a perfect sync would look in this test. A shift that stays the same during a whole bag cannot be seen, so PASS does not prove there is none."),
    ]
    return story


def build(results, notes, path):
    bags = list(results)
    kinds = {k: [b for b in bags if b.startswith(k)] for k in ("moving", "standing")}
    kinds = {k: v for k, v in kinds.items() if v}
    short = {b: b.replace("standing_still", "standing").rsplit("_", 1)[0].replace("_", " ") for b in bags}
    m = {b: results[b]["methods"] for b in bags}
    value = lambda b, method, key: m[b]["methods"].get(method, {}).get(key, float("nan"))
    tuned = {x: f"{x}, tuned" for x in METHODS}
    classical = max(METHODS, key=lambda x: mean([value(b, tuned[x], "score_pct") for b in bags]))
    versus = lambda b, key: m[b]["network_against"][tuned[classical]][key]
    reach = len(m[bags[0]]["found_pct_by_ring"]["network"])
    p = lambda text: Paragraph(text, BODY)

    story = [Paragraph("Echolocation test results", ParagraphStyle("t", parent=H1, fontSize=22, leading=27)),
             Paragraph(f"{len(bags)} recordings, {datetime.date.today():%d %B %Y}. Robot: Spot with 7 microphones and one speaker. Right answer: LiDAR.", SMALL),
             Spacer(1, 6), Paragraph("1. Summary", H1)]
    story += [Paragraph(f, BULLET, bulletText="•") for f in notes.get("findings", [])]
    rows = []
    for label, key, digits, unit in (("Score", "score_pct", 1, "%"), ("Obstacles found", "found_pct", 1, "%"), ("Precision", "precision_pct", 1, "%"),
                                     ("Wrong reports per scan", "wrong_reports_per_scan", 1, ""), ("Wrong directions", "wrong_directions_pct", 1, "%")):
        rows.append([label] + [number(mean([value(b, x, key) for b in group]), digits, unit)
                               for group in (*kinds.values(), bags) for x in ("network", tuned[classical])])
    rows.append(["Range error where both report"] + [number(mean([versus(b, k) for b in group]), 0, " cm") for group in (*kinds.values(), bags)
                                                     for k in ("paired_range_error_network_cm", "paired_range_error_classical_cm")])
    story += [Paragraph(f"Network against the best classical method ({classical}, tuned on other places)", H2),
              table([""] + [f"{g}: {x}" for g in (*kinds, "all") for x in ("network", "classical")], rows, [2.4] + [1.1] * (2 * len(kinds) + 2)),
              Spacer(1, 4), Paragraph("Average over the bags, each bag counting the same. Section 2 explains the words.", SMALL)]
    live = [results[b]["sync"]["syncs"]["robot (live)"] for b in bags]
    offline = [results[b]["sync"]["syncs"].get("training (offline)") for b in bags]
    rows = []
    for name, group in (*kinds.items(), ("all", bags)):
        exact, loose = pooled(results, group, 0), pooled(results, group, 1)
        rows.append([name] + [number(v, 1, "%") for v in (exact[2], exact[3], loose[2], loose[3])])
    story += [Paragraph("Occupancy map, 10 cm cells, all cells within 5 m", H2),
              table(["bags", "TP rate, same cell", "FP rate, same cell", "TP rate, one cell off allowed", "FP rate, one cell off allowed"], rows, [1.2, 1, 1, 1, 1]),
              Paragraph("Microphone sync, at most one sample apart", H2),
              p(f"Live sync on the robot: <b>{sum(r['verdict'] == 'PASS' for r in live)} of {len(live)}</b> bags pass. "
                f"Offline sync for training: <b>{sum(bool(r) and r['verdict'] == 'PASS' for r in offline)} of {len(offline)}</b> pass.")]

    places = notes.get("places", {})
    story += [KeepTogether([Paragraph("The recordings", H2),
              table(["bag", "place", "scans scored", "directions with an obstacle", "LiDAR cells occupied / free"],
                    [[short[b], Paragraph(places.get(b.split("_")[-2], "-"), CELL), m[b]["scans"], f"{100 * m[b]['obstacles'] / m[b]['scored_directions']:.0f}%",
                      f"{results[b]['occupancy']['lidar_occupied']} / {results[b]['occupancy']['lidar_free']}"] for b in bags], [1.2, 3.2, 1, 1.4, 1.6])]), Spacer(1, 10)]
    story += explain()

    story += [Spacer(1, 10), Paragraph("3. Network against classical methods", H1),
              p("Every method reads the same echo images. The classical ones may also average the last 4 images and subtract the average background, "
                "and their settings were tuned on the bags from the other places."),
              KeepTogether([Paragraph("Score per bag (%), higher is better", H2),
              bars([short[b].replace(" ", "\n") for b in bags], {"network": [value(b, "network", "score_pct") for b in bags],
                                                                 **{x: [value(b, tuned[x], "score_pct") for b in bags] for x in METHODS}}, "score (%)", 6.5)])]
    names = {"network": "network", **{k: k for x in METHODS for k in (tuned[x], f"{x}, best case")}}
    rows = [[n] + [number(mean([value(b, k, c) for b in bags]), d, u) for c, d, u in
                   (("score_pct", 1, "%"), ("found_pct", 1, "%"), ("precision_pct", 1, "%"), ("wrong_reports_per_scan", 1, ""), ("wrong_directions_pct", 1, "%"))]
            for k, n in names.items()]
    story += [Paragraph("Average over all bags", H2),
              table(["method", "score", "found", "precision", "wrong reports per scan", "wrong directions"], rows, [2, 1, 1, 1, 1.2, 1.2], bold=(0,))]
    rows = []
    for b in bags:
        a, c = versus(b, "wrong_directions_lower_95"), versus(b, "range_error_lower_95")
        rows.append([short[b], f"{number(versus(b, 'wrong_directions_lower_pct'), 0, '%')}  [{number(a[0], 0)}, {number(a[1], 0)}]",
                     f"{number(versus(b, 'range_error_lower_pct'), 0, '%')}  [{number(c[0], 0)}, {number(c[1], 0)}]",
                     f"{number(versus(b, 'paired_range_error_classical_cm'), 0)} to {number(versus(b, 'paired_range_error_network_cm'), 0)} cm"])
    story += [KeepTogether([Paragraph(f"How much lower is the network's error than {classical} (tuned)?", H2),
              table(["bag", "wrong directions, lower by", "range error where both report, lower by", "that is, from / to"], rows, [1.2, 1.6, 1.8, 1.3]),
              Spacer(1, 3), Paragraph("Negative = the network is worse. In brackets: 95% interval from redrawing 5-second blocks of the same bag. It says how steady the result "
                                      "is within that bag, not how it would be in another place.", SMALL)])]
    key = "found_pct_at_network_wrong_reports"
    story += [KeepTogether([Paragraph("Obstacles found with no more wrong reports than the network (%)", H2),
                            bars([short[b].replace(" ", "\n") for b in bags], {x: [m[b][key][x] for b in bags] for x in ("network", *METHODS)}, "found (%)", 6),
                            Paragraph("The fairest single comparison: every classical method is turned down until it makes no more wrong reports than the network. "
                                      "Its settings are picked on the test bag here, in its favour.", SMALL)]),
              KeepTogether([Paragraph("Obstacles found, by distance (%), average over all bags", H2),
                            bars([f"{k}-{k + 1} m" for k in range(reach)],
                                 {x: [mean([m[b]["found_pct_by_ring"][y][k] for b in bags]) for k in range(reach)] for x, y in {"network": "network", **tuned}.items()},
                                 "found (%)", 6),
                            Paragraph("Classical methods can look better far away because they report something in almost every direction, and some of those guesses land right. "
                                      "Read this chart together with precision. A bag counts in a ring only if it has obstacles there.", SMALL)])]

    story += [PageBreak(), Paragraph("4. Occupancy map", H1), p("Cells count as occupied above 50% probability. TP and FP are numbers of cells.")]
    rows = []
    for b in bags:
        e, o = (occupancy_row(results[b]["occupancy"], t) for t in (0, 1))
        rows.append([short[b], e["TP"], e["FP"], e["FN"], number(e["true_positive_rate_pct"], 1, "%"), number(e["false_positive_rate_pct"], 1, "%"),
                     number(o["true_positive_rate_pct"], 1, "%"), number(o["false_positive_rate_pct"], 1, "%"), e["echo_occupied_without_truth"]])
    story += [table(["bag", "TP", "FP", "missed", "TP rate", "FP rate", "TP rate, one off", "FP rate, one off", "no truth"], rows, [1.4, .8, .8, .8, 1, 1, 1.1, 1.1, .9]),
              Spacer(1, 3), Paragraph("\"No truth\" = occupied in the echo map where the LiDAR never looked, such as behind walls. They are in none of the other numbers.", SMALL)]
    for name, group in kinds.items():
        rows = []
        for hi in range(1, reach + 1):
            e, o = pooled(results, group, 0, 0, hi), pooled(results, group, 1, 0, hi)
            rows.append([f"within {hi} m", e[0], e[1]] + [number(v, 1, "%") for v in (e[2], e[3], o[2], o[3])])
        story.append(KeepTogether([Paragraph(f"By distance, all {name} bags together", H2),
                                   table(["distance", "TP", "FP", "TP rate", "FP rate", "TP rate, one off", "FP rate, one off"], rows, [1.3, .8, .8, 1, 1, 1.2, 1.2])]))
    story += [PageBreak(), Paragraph("The maps", H2),
              p("Blue = found (TP), orange = false positive, violet = missed, white = free, light grey = not seen by the LiDAR, "
                "darker grey = echo map occupied without LiDAR truth, black line = robot path.")]
    cells = []
    for b in bags:
        file = os.path.join(os.path.dirname(path), f"{b}_occupancy.png")
        if os.path.exists(file):
            image = plt.imread(file)[:, :, :3]
            dark = image.max(axis=2) < 0.2  #the axes' frame: cut the picture's own title and legend off, they are in the text here
            rows, cols = np.flatnonzero(dark.mean(axis=1) > 0.4), np.flatnonzero(dark.mean(axis=0) > 0.3)
            if len(rows) and len(cols):
                image = image[rows[0]:rows[-1] + 75, max(cols[0] - 75, 0):cols[-1] + 2]
            fig, ax = plt.subplots(figsize=(4, 4 * image.shape[0] / image.shape[1]))
            ax.imshow(image)
            ax.axis("off")
            fig.subplots_adjust(0, 0, 1, 1)
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=220)
            plt.close(fig)
            buffer.seek(0)
            shape = image.shape[0] / image.shape[1]
            w = min(WIDTH / 2 - 14, 5.1 * cm / shape)  #four rows of maps fit on a page
            cells.append([Paragraph(f"<b>{short[b]}</b> (axes in m)", CELL), Image(buffer, w, w * shape, hAlign="LEFT")])
    cells += [""] * (len(cells) % 2)
    story.append(Table([cells[i:i + 2] for i in range(0, len(cells), 2)], colWidths=[WIDTH / 2] * 2, style=[("VALIGN", (0, 0), (-1, -1), "TOP")]))

    story += [PageBreak(), Paragraph("5. Microphone sync", H1),
              p("Requirement: after synchronisation, the timing offset between any two microphone channels must be no more than one sample.")]
    rows = []
    for b in bags:
        s = results[b]["sync"]
        row = [short[b], number(s["before_sync_largest_offset_median"], 0), number(s["perfect_sync"]["pings_within_limit_pct"], 0, "%")]
        for sync in ("robot (live)", "training (offline)"):
            r = s["syncs"].get(sync)
            row += [r["verdict"], number(r["pings_within_limit_pct"], 0, "%"), f"{r['largest_offset_median']:.1f} / {r['largest_offset_95pct']:.1f}"] if r else ["-"] * 3
        rows.append(row)
    story += [table(["bag", "before sync (samples)", "perfect sync would get", "live", "live: pings within 1", "live: offset median / 95%", "offline", "offline: pings within 1",
                     "offline: offset median / 95%"], rows, [1.3, 1, 1, .8, 1, 1.3, .8, 1, 1.3]),
              Spacer(1, 3), Paragraph("Offset = the largest between any two of the 7 microphones in one ping, in samples. Median: half the pings are below it. 95%: nearly all are.", SMALL),
              p(f"Microphones lose USB packets now and then: between {min(results[b]['sync']['ping_steps_with_packet_jump_pct'] for b in bags):.1f}% and "
                f"{max(results[b]['sync']['ping_steps_with_packet_jump_pct'] for b in bags):.1f}% of neighbouring pings have such a jump (384 samples). "
                "If one falls between a chirp and its echo, no sync on the chirp can repair that ping.")]

    story += [Paragraph("6. Speed and memory", H1)]
    if notes.get("speed_note"):
        story.append(p(notes["speed_note"]))
    rows = []
    for b in bags:
        i = results[b]["inference"]
        rows.append([short[b], *(number(i["ms"][k]["median"], 0) for k in ("sync", "image", "network", "total")), number(i["ms"]["total"]["p95"], 0),
                     number(i["ram_process_peak_gb"], 2), number(i["cpu_cores"], 1)])
    device = results[bags[0]]["inference"]["device"].replace("ExecutionProvider", "")
    story += [table(["bag", "sync (ms)", "echo image (ms)", "network (ms)", "total (ms)", "total, 95% (ms)", "peak RAM (GB)", "CPU cores"], rows, [1.4, 1, 1, 1, 1, 1, 1, 1]),
              Spacer(1, 3), Paragraph(f"Time per scan, median of {results[bags[0]]['inference']['scans']}, on: {device}. RAM = Python, onnxruntime and the model together. "
                                      "The chirps come every 100 ms, so the total must stay below that. Not included: ROS and the roughly 50 ms of listening per chirp.", SMALL),
              Paragraph("7. What these results do not show", H1)]
    for text in ("The LiDAR is not a perfect answer: glass, and things above or below its one height, count against the echo methods even when they are right.",
                 "Pings 0.1 s apart are nearly the same, above all when standing still. A standing bag is one viewpoint, however many scans it has.",
                 "Both maps use the same odometry, so the map results test the sensing, not how well the robot knows where it is.",
                 f"{len(bags)} one-minute bags from {len({b.split('_')[-2] for b in bags})} places. Other places can give other numbers.",
                 *notes.get("limits", [])):
        story.append(Paragraph(text, BULLET, bulletText="•"))

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc.page}")
        canvas.drawString(2 * cm, 1.1 * cm, "Echolocation test results")

    SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.8 * cm,
                      title="Echolocation test results").build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="PDF report from the results of run_all.py.")
    parser.add_argument("--results", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    notes_path = os.path.join(args.results, "notes.json")
    notes = json.load(open(notes_path)) if os.path.exists(notes_path) else {}
    build(load(args.results), notes, os.path.join(args.results, "report.pdf"))


if __name__ == "__main__":
    main()
