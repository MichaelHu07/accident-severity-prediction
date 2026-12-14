"""4-slide PDF: preliminary results section (2–3 min)."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "Prelim_Results_4slides.pdf"
W, H = 13.333, 7.50
NAVY = "#1B365D"
ACCENT = "#C45C26"
GREEN = "#2F6B4F"
GOLD = "#C9A227"
GRAY = "#4A5560"
LIGHT = "#F4F6F8"
ROW_HILITE = "#E8F0EA"
MUTED = "#6B7280"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})


def new_slide():
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0, H - 0.92), W, 0.92, color=NAVY, lw=0))
    ax.add_patch(mpatches.Rectangle((0, 0), W, 0.38, color=NAVY, lw=0))
    ax.text(0.38, 0.16, "CS 334  ·  US Accidents severity  ·  preliminary results  ·  500k development sample",
            color="white", fontsize=9, va="center")
    return fig, ax


def header(ax, title, k, n=4):
    ax.text(0.42, H - 0.48, title, color="white", fontsize=22, fontweight="bold", va="center")
    ax.text(W - 0.42, H - 0.48, f"{k} / {n}", color="white", fontsize=12, ha="right", va="center")


def card(ax, x, y, w, h, fc=LIGHT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor="#D0D5DD", lw=0.8))


def slide1(pdf):
    fig, ax = new_slide()
    header(ax, "What we actually ran  (preprocessing + protocol)", 1)

    # left column: data
    card(ax, 0.35, 4.15, 6.2, 2.15)
    ax.text(0.55, 6.05, "Data (honest splits)", fontsize=13, fontweight="bold", color=NAVY)
    lines = [
        "500k-row development sample  ·  full 7.7M parquet cached, not scored yet",
        "Locked test (unused): Year=2023  or  State in {GA, OH, AZ, NJ}",
        "Random 80/20  ·  Temporal train 2016–19 / val 2021–22  ·  State holdout",
        "Severity 1–4 is traffic-flow impact, not injury. High-impact = 3 or 4.",
    ]
    for i, t in enumerate(lines):
        ax.text(0.55, 5.68 - 0.38 * i, "•  " + t, fontsize=10.5, color=GRAY, va="center")

    card(ax, 6.75, 4.15, 6.2, 2.15)
    ax.text(6.95, 6.05, "Preprocessing (train-only fit)", fontsize=13, fontweight="bold", color=NAVY)
    lines = [
        "Leakage dropped: End_Time, Distance(mi), Description, End lat/lng",
        "Location (28): lat/lng, state, county, 0.5° grid, 13 road flags",
        "Weather (10): temp, wind, precip, visibility + missingness flags",
        "Median impute, scale, one-hot, weather 140 strings -> 8 groups",
    ]
    for i, t in enumerate(lines):
        ax.text(6.95, 5.68 - 0.38 * i, "•  " + t, fontsize=10.5, color=GRAY, va="center")

    card(ax, 0.35, 1.55, 12.6, 2.40, fc="#F7F1EA")
    ax.text(0.55, 3.68, "Models, metric, and why accuracy is the wrong score",
            fontsize=13, fontweight="bold", color=NAVY)
    ax.text(0.55, 3.22,
            "Ladder: Dummy (majority)  >  Logistic regression  >  kNN (k=25)  >  MLP (64,32)  >  Random forest (200 trees, balanced).",
            fontsize=11, color=GRAY)
    ax.text(0.55, 2.72,
            "Headline metric: AUPRC_high  =  average precision of P(Severity >= 3).  Dummy AUPRC equals the base rate.",
            fontsize=11, color=GRAY)
    ax.text(0.55, 2.18,
            "Random-split val is 19.5% high-impact so Dummy AUPRC = 0.195, accuracy = 80% (always predict 2).  Temporal val is only 8.6% high-impact.",
            fontsize=11, color=GRAY)
    ax.text(0.55, 1.72,
            "Every number below is from the shared evaluate() on load_data() — same splits, same features, no homemade preprocessing.",
            fontsize=11, color=GRAY, style="italic")
    pdf.savefig(fig)
    plt.close(fig)


def slide2(pdf):
    fig, ax = new_slide()
    header(ax, "Main result: location vs weather vs both", 2)

    ax.text(0.42, 6.32, "Val AUPRC_high  ·  random split  ·  n = 89,354  ·  Dummy floor = 0.195",
            fontsize=11, color=MUTED)

    cols = ["Model", "Location", "Weather", "Both", "Lift (both)", "Winner"]
    rows = [
        ["Dummy", "0.195", "0.195", "0.195", "1.00x", "--"],
        ["Logistic regression", "0.291", "0.300", "0.369", "1.89x", "both"],
        ["kNN", "0.414", "0.298", "0.372", "1.91x", "location"],
        ["Neural net (MLP)", "0.380", "0.331", "0.451", "2.32x", "both"],
        ["Random forest", "0.389", "0.326", "0.483", "2.48x", "both"],
    ]
    x0, y0 = 0.42, 5.95
    cw = [2.55, 1.45, 1.45, 1.45, 1.55, 1.45]
    xs = [x0]
    for w in cw[:-1]:
        xs.append(xs[-1] + w)
    # header
    ax.add_patch(mpatches.Rectangle((x0 - 0.08, y0 - 0.42), sum(cw) + 0.08, 0.46, color=NAVY, lw=0))
    for x, h in zip(xs, cols):
        ax.text(x + 0.08, y0 - 0.20, h, color="white", fontsize=10.5, fontweight="bold", va="center")
    for r, row in enumerate(rows):
        y = y0 - 0.48 - r * 0.48
        best = r == 4
        ax.add_patch(mpatches.Rectangle((x0 - 0.08, y - 0.22), sum(cw) + 0.08, 0.46,
                                        color=ROW_HILITE if best else ("white" if r % 2 == 0 else LIGHT), lw=0))
        for c, (x, val) in enumerate(zip(xs, row)):
            weight = "bold" if best or c == 0 else "normal"
            color = GREEN if (best and c in (3, 4)) else NAVY if best else GRAY
            ax.text(x + 0.08, y, val, color=color, fontsize=11.5, fontweight=weight, va="center")

    # callout
    card(ax, 10.05, 3.35, 2.90, 2.70, fc="#E8F0EA")
    ax.text(11.50, 5.70, "BEST", fontsize=10, fontweight="bold", color=GREEN, ha="center")
    ax.text(11.50, 5.22, "Random forest", fontsize=13, fontweight="bold", color=NAVY, ha="center")
    ax.text(11.50, 4.82, "location + weather", fontsize=11, color=GRAY, ha="center")
    ax.text(11.50, 4.28, "0.483", fontsize=28, fontweight="bold", color=GREEN, ha="center")
    ax.text(11.50, 3.78, "AUPRC_high", fontsize=10, color=MUTED, ha="center")
    ax.text(11.50, 3.52, "2.48x Dummy   |   macro-F1 0.390", fontsize=9, color=GRAY, ha="center")

    # bars
    axb = fig.add_axes([0.055, 0.095, 0.55, 0.32])
    models = ["Dummy", "LR", "kNN", "MLP", "RF"]
    loc = [0.195, 0.291, 0.414, 0.380, 0.389]
    wea = [0.195, 0.300, 0.298, 0.331, 0.326]
    both = [0.195, 0.369, 0.372, 0.451, 0.483]
    import numpy as np
    x = np.arange(len(models))
    w = 0.26
    axb.bar(x - w, loc, w, label="location", color="#5B7C99")
    axb.bar(x, wea, w, label="weather", color=ACCENT)
    axb.bar(x + w, both, w, label="both", color=GREEN)
    axb.axhline(0.195, color=MUTED, ls=":", lw=1)
    axb.set_xticks(x)
    axb.set_xticklabels(models, fontsize=9)
    axb.set_ylabel("AUPRC_high", fontsize=9)
    axb.set_ylim(0, 0.55)
    axb.tick_params(labelsize=8)
    axb.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.set_title("Location beats weather; both wins except kNN", fontsize=10, color=NAVY, loc="left", pad=6)

    ax.text(8.15, 2.85, "Takeaways", fontsize=12, fontweight="bold", color=NAVY)
    takes = [
        "Location beats weather for kNN, MLP, RF.",
        "Weather alone is weak (1.5-1.7x Dummy).",
        "kNN prefers location-only (weather is noise).",
        "RF on both is frozen for teammates.",
    ]
    for i, t in enumerate(takes):
        ax.text(8.15, 2.50 - 0.32 * i, "•  " + t, fontsize=10.5, color=GRAY)
    pdf.savefig(fig)
    plt.close(fig)


def slide3(pdf):
    fig, ax = new_slide()
    header(ax, "Three findings that change how we model this", 3)

    # three cards
    boxes = [
        (0.35, 3.42, 4.05, 2.78, "#F7F1EA", "1. Accuracy is a trap",
         "Dummy accuracy = 80% (always\npredict Severity 2) with 0 recall\non classes 3 and 4.\n\nNo class_weight: RF AUPRC 0.541\nbut recall_4 collapses to 0.002.\n\nWe keep balanced RF so rare\nhigh-impact crashes stay visible."),
        (4.60, 3.42, 4.05, 2.78, "#EAF2F7", "2. Time shift is real",
         "RF lift 2.48x (random)\nto 1.71x (temporal).\nAUPRC_high 0.483 to 0.148.\n\nHigh-impact share fell from\n~30% (2016-19) to ~9% (2021-22).\n\nA random split overstates\ndeployment performance."),
        (8.85, 3.42, 4.10, 2.78, "#E8F0EA", "3. Train vs val (both)",
         "LR    train 0.366  val 0.369\nMLP   train 0.468  val 0.451\nkNN   train 0.452  val 0.372\nRF    train 0.645  val 0.483\n\nRF overfits some, but still\nhas the best val score.\nLR does not overfit; it\nunderfits the rare classes."),
    ]
    for x, y, w, h, fc, title, body in boxes:
        card(ax, x, y, w, h, fc=fc)
        ax.text(x + 0.18, y + h - 0.28, title, fontsize=12.5, fontweight="bold", color=NAVY, va="center")
        ax.text(x + 0.18, y + h - 0.55, body, fontsize=10, color=GRAY, va="top", linespacing=1.32)

    card(ax, 0.35, 0.50, 12.60, 2.72)
    ax.text(0.55, 2.95, "Class-imbalance variants  |  RF, both, random val  |  AUPRC uses probabilities, so thresholds do not change it",
            fontsize=11, fontweight="bold", color=NAVY)

    cols = ["Variant", "AUPRC_high", "macro-F1", "recall_3", "recall_4", "What it means"]
    rows = [
        ["Balanced (frozen)", "0.483", "0.390", "0.654", "0.515", "Best operating point for rare-class recall"],
        ["No class_weight", "0.541", "0.316", "0.250", "0.002", "Better ranking; accuracy trap on class 4"],
        ["Undersample class 2", "0.519", "0.363", "0.740", "0.071", "Helps 3, still misses 4"],
        ["Threshold 0.30 on P(high)", "0.483", "0.268", "0.834", "0.603", "Same ranking; more 3/4 predicted"],
    ]
    x0, y0 = 0.55, 2.58
    cw = [2.55, 1.45, 1.35, 1.25, 1.25, 4.40]
    xs = [x0]
    for w in cw[:-1]:
        xs.append(xs[-1] + w)
    ax.add_patch(mpatches.Rectangle((x0 - 0.06, y0 - 0.18), sum(cw) + 0.04, 0.36, color=NAVY, lw=0))
    for x, h in zip(xs, cols):
        ax.text(x, y0, h, color="white", fontsize=9.5, fontweight="bold", va="center")
    for r, row in enumerate(rows):
        y = y0 - 0.42 - r * 0.42
        ax.add_patch(mpatches.Rectangle((x0 - 0.06, y - 0.18), sum(cw) + 0.04, 0.40,
                                        color=ROW_HILITE if r == 0 else ("white" if r % 2 else LIGHT), lw=0))
        for c, (x, val) in enumerate(zip(xs, row)):
            ax.text(x, y, val, color=GREEN if r == 0 and c else (NAVY if r == 0 else GRAY),
                    fontsize=10, fontweight="bold" if r == 0 else "normal", va="center")
    pdf.savefig(fig)
    plt.close(fig)


def slide4(pdf):
    fig, ax = new_slide()
    header(ax, "Vs. existing work  ·  and we are on track", 4)

    card(ax, 0.35, 3.70, 6.35, 2.60)
    ax.text(0.55, 6.02, "How this differs from typical US-Accidents papers",
            fontsize=12.5, fontweight="bold", color=NAVY)
    body = (
        "Moosavi et al. (2019) released the dataset. A large follow-up\n"
        "literature (and most Kaggle notebooks) reports 80-90% accuracy\n"
        "with RF/XGBoost while using Distance(mi), duration, and often\n"
        "the crash description - features recorded after impact and that\n"
        "literally define Severity in this data.\n\n"
        "We strip that leakage. Report-time location + weather only.\n"
        "We score AUPRC against a Dummy floor, not raw accuracy."
    )
    ax.text(0.55, 3.88, body, fontsize=10.5, color=GRAY, va="bottom", linespacing=1.38)

    card(ax, 6.90, 3.70, 6.05, 2.60, fc="#E8F0EA")
    ax.text(7.10, 6.02, "Our baseline vs that literature",
            fontsize=12.5, fontweight="bold", color=NAVY)
    body = (
        "Dummy already gets ~80% accuracy.\n"
        "A 0.483 AUPRC_high (2.48x Dummy) is a real\n"
        "ranking signal from place and weather - not\n"
        "a restatement of how long the road was closed.\n\n"
        "Temporal lift 1.71x is the number that should\n"
        "be compared to a deployed system, not 2.48x."
    )
    ax.text(7.10, 3.88, body, fontsize=10.5, color=GRAY, va="bottom", linespacing=1.38)

    # timeline
    card(ax, 0.35, 0.55, 12.60, 2.95)
    ax.text(0.55, 3.20, "Project status - on track for the locked test on Dec 9",
            fontsize=13, fontweight="bold", color=NAVY)

    milestones = [
        ("Done", GREEN, "RQ1 ladder\nRF frozen in\nbest_configs.py"),
        ("Done", GREEN, "7.7M parquet\nready (7,728,394\nrows, unused)"),
        ("This week", ACCENT, "Full-file rerun\nof frozen RF /\nLR / MLP"),
        ("RQ2 / RQ3", NAVY, "Transfer gaps\n+ which features\nactually matter"),
        ("Dec 9", GOLD, "Unlock test\nONCE. 2023 and\nGA/OH/AZ/NJ"),
    ]
    n = len(milestones)
    yline = 2.15
    x0, x1 = 1.15, 12.15
    ax.plot([x0, x1], [yline, yline], color="#D0D5DD", lw=3, zorder=1)
    for i, (tag, col, txt) in enumerate(milestones):
        x = x0 + i * (x1 - x0) / (n - 1)
        ax.scatter([x], [yline], s=90, color=col, zorder=2)
        ax.text(x, yline + 0.38, tag, ha="center", fontsize=10, fontweight="bold", color=col)
        ax.text(x, yline - 0.28, txt, ha="center", va="top", fontsize=10, color=GRAY)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        slide1(pdf)
        slide2(pdf)
        slide3(pdf)
        slide4(pdf)
        d = pdf.infodict()
        d["Title"] = "CS 334 Preliminary Results — Accident Severity"
        d["Author"] = "Vivian Cao, Justin Han, Michael Hu"
    print("wrote", OUT)


if __name__ == "__main__":
    main()
