"""Build an editable 16:9 PPTX of the 4 preliminary-results slides.

All titles, bullets, tables, and the bar chart are native PowerPoint objects
(not screenshots). Open in PowerPoint / Keynote / Google Slides and edit text.
"""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

OUT = Path(__file__).resolve().parent / "Prelim_Results_4slides.pptx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0x4A, 0x55, 0x60)
MUTED = RGBColor(0x6B, 0x72, 0x80)
GREEN = RGBColor(0x2F, 0x6B, 0x4F)
ACCENT = RGBColor(0xC4, 0x5C, 0x26)
GOLD = RGBColor(0xC9, 0xA2, 0x27)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)
ROW_H = RGBColor(0xE8, 0xF0, 0xEA)
CREAM = RGBColor(0xF7, 0xF1, 0xEA)
BLUEG = RGBColor(0xEA, 0xF2, 0xF7)
LINE = RGBColor(0xD0, 0xD5, 0xDD)
LOC_C = RGBColor(0x5B, 0x7C, 0x99)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def rgb_hex(c: RGBColor) -> str:
    return f"{c[0]:02X}{c[1]:02X}{c[2]:02X}"


def set_run(run, size, color, bold=False, italic=False, name="Calibri"):
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    # latin + ea so Mac/Windows both show Calibri / fallback cleanly
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", name)


def add_textbox(slide, l, t, w, h, text, size=14, color=GRAY, bold=False,
                italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name="Calibri"):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr",
                                         MSO_ANCHOR.BOTTOM: "b"}[anchor])
    except Exception:
        pass
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    p.space_before = Pt(0)
    run = p.add_run()
    run.text = text
    set_run(run, size, color, bold=bold, italic=italic, name=name)
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    return box


def add_bullets(slide, l, t, w, h, lines, size=13, color=GRAY, spacing=6):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.02)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.space_after = Pt(spacing)
        p.space_before = Pt(0)
        run = p.add_run()
        run.text = "•  " + line
        set_run(run, size, color)
    return box


def add_rect(slide, l, t, w, h, fill, line=None, rounded=True):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, l, t, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    # no click-to-edit on the fill itself
    shp.shadow.inherit = False
    return shp


def style_cell(cell, text, size=12, color=GRAY, bold=False, fill=None, align=PP_ALIGN.LEFT):
    cell.text = ""
    tf = cell.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size, color, bold=bold)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    # vertical center
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcPr.set("anchor", "ctr")


def add_table(slide, l, t, w, h, headers, rows, col_widths=None, highlight_row=None):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, l, t, w, h)
    table = table_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = cw
    for j, htxt in enumerate(headers):
        style_cell(table.cell(0, j), htxt, size=11, color=WHITE, bold=True, fill=NAVY,
                   align=PP_ALIGN.CENTER if j else PP_ALIGN.LEFT)
    for i, row in enumerate(rows):
        best = highlight_row is not None and i == highlight_row
        fill = ROW_H if best else (WHITE if i % 2 else LIGHT)
        for j, val in enumerate(row):
            style_cell(
                table.cell(i + 1, j), val,
                size=12,
                color=GREEN if best and j else (NAVY if best else GRAY),
                bold=best or j == 0,
                fill=fill,
                align=PP_ALIGN.CENTER if j else PP_ALIGN.LEFT,
            )
    # row heights
    for r in range(n_rows):
        table.rows[r].height = int(h / n_rows)
    return table_shape


def header_bar(slide, title, k, n=4):
    add_rect(slide, 0, 0, SLIDE_W, Inches(0.88), NAVY, rounded=False)
    add_rect(slide, 0, Inches(7.14), SLIDE_W, Inches(0.36), NAVY, rounded=False)
    add_textbox(slide, Inches(0.35), Inches(0.18), Inches(11.4), Inches(0.55),
                title, size=26, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, Inches(11.7), Inches(0.22), Inches(1.3), Inches(0.48),
                f"{k} / {n}", size=14, color=WHITE, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, Inches(0.35), Inches(7.16), Inches(12.6), Inches(0.30),
                "CS 334  |  US Accidents severity  |  preliminary results  |  500k development sample",
                size=10, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def slide1(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header_bar(s, "What we actually ran  (preprocessing + protocol)", 1)

    add_rect(s, Inches(0.32), Inches(1.08), Inches(6.22), Inches(2.55), LIGHT, LINE)
    add_textbox(s, Inches(0.48), Inches(1.16), Inches(5.9), Inches(0.36),
                "Data (honest splits)", size=16, color=NAVY, bold=True)
    add_bullets(s, Inches(0.42), Inches(1.50), Inches(6.0), Inches(2.00), [
        "500k-row development sample; full 7.7M parquet cached, not scored yet",
        "Locked test (unused): Year=2023 or State in {GA, OH, AZ, NJ}",
        "Random 80/20; temporal train 2016-19 / val 2021-22; state holdout",
        "Severity 1-4 is traffic-flow impact, not injury. High-impact = 3 or 4.",
    ], size=13, spacing=8)

    add_rect(s, Inches(6.76), Inches(1.08), Inches(6.22), Inches(2.55), LIGHT, LINE)
    add_textbox(s, Inches(6.92), Inches(1.16), Inches(5.9), Inches(0.36),
                "Preprocessing (train-only fit)", size=16, color=NAVY, bold=True)
    add_bullets(s, Inches(6.86), Inches(1.50), Inches(6.0), Inches(2.00), [
        "Leakage dropped: End_Time, Distance(mi), Description, End lat/lng",
        "Location (28): lat/lng, state, county, 0.5 deg grid, 13 road flags",
        "Weather (10): temp, wind, precip, visibility + missingness flags",
        "Median impute, scale, one-hot; weather 140 strings -> 8 groups",
    ], size=13, spacing=8)

    add_rect(s, Inches(0.32), Inches(3.80), Inches(12.66), Inches(3.18), CREAM, LINE)
    add_textbox(s, Inches(0.48), Inches(3.90), Inches(12.3), Inches(0.38),
                "Models, metric, and why accuracy is the wrong score",
                size=16, color=NAVY, bold=True)
    add_textbox(s, Inches(0.48), Inches(4.32), Inches(12.3), Inches(0.42),
                "Ladder: Dummy (majority)  >  Logistic regression  >  kNN (k=25)  >  MLP (64,32)  >  Random forest (200 trees, balanced).",
                size=15, color=GRAY)
    add_textbox(s, Inches(0.48), Inches(4.78), Inches(12.3), Inches(0.50),
                "Headline metric: AUPRC_high  =  average precision of P(Severity >= 3). Dummy AUPRC equals the base rate.",
                size=15, color=GRAY)
    add_textbox(s, Inches(0.48), Inches(5.30), Inches(12.3), Inches(0.70),
                "Random-split val is 19.5% high-impact, so Dummy AUPRC = 0.195 and accuracy = 80% (always predict 2). Temporal val is only 8.6% high-impact.",
                size=15, color=GRAY)
    add_textbox(s, Inches(0.48), Inches(6.05), Inches(12.3), Inches(0.70),
                "Every number below is from the shared evaluate() on load_data() — same splits, same features, no homemade preprocessing.",
                size=14, color=GRAY, italic=True)

    set_notes(s, (
        "We are predicting how badly a crash will block traffic — severity one through four — "
        "from only what you know at report time: location and weather. The full file is seven "
        "point seven million rows. We develop on a five hundred thousand row sample. Twenty "
        "twenty-three, and the states Georgia, Ohio, Arizona, and New Jersey, are locked. "
        "Nobody on the team has scored them.\n\n"
        "Two preprocessing choices matter. First, we throw out leakage. Distance, end time, "
        "and the written description are recorded after the crash, and in this dataset they "
        "basically are the severity label. Second, every imputer, scaler, and one-hot encoding "
        "is fit on training rows only.\n\n"
        "We do not report accuracy. A dummy that always predicts severity two already gets "
        "eighty percent accuracy and zero recall on three and four. Our headline number is "
        "AUPRC for high-impact crashes. On a random split the dummy floor is point one nine five."
    ))
    return s


def slide2(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header_bar(s, "Main result: location vs weather vs both", 2)
    add_textbox(s, Inches(0.32), Inches(0.95), Inches(9.6), Inches(0.32),
                "Val AUPRC_high  |  random split  |  n = 89,354  |  Dummy floor = 0.195",
                size=13, color=MUTED)

    headers = ["Model", "Location", "Weather", "Both", "Lift (both)", "Winner"]
    rows = [
        ["Dummy", "0.195", "0.195", "0.195", "1.00x", "--"],
        ["Logistic regression", "0.291", "0.300", "0.369", "1.89x", "both"],
        ["kNN", "0.414", "0.298", "0.372", "1.91x", "location"],
        ["Neural net (MLP)", "0.380", "0.331", "0.451", "2.32x", "both"],
        ["Random forest", "0.389", "0.326", "0.483", "2.48x", "both"],
    ]
    add_table(
        s, Inches(0.32), Inches(1.30), Inches(9.55), Inches(2.55),
        headers, rows,
        col_widths=[Inches(2.35), Inches(1.40), Inches(1.40), Inches(1.40), Inches(1.55), Inches(1.45)],
        highlight_row=4,
    )

    add_rect(s, Inches(10.05), Inches(1.30), Inches(2.95), Inches(2.55), ROW_H, LINE)
    add_textbox(s, Inches(10.10), Inches(1.38), Inches(2.85), Inches(0.28),
                "BEST", size=12, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(10.10), Inches(1.64), Inches(2.85), Inches(0.32),
                "Random forest", size=16, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(10.10), Inches(1.94), Inches(2.85), Inches(0.26),
                "location + weather", size=13, color=GRAY, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(10.10), Inches(2.22), Inches(2.85), Inches(0.70),
                "0.483", size=36, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(10.10), Inches(2.90), Inches(2.85), Inches(0.24),
                "AUPRC_high", size=12, color=MUTED, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(10.10), Inches(3.16), Inches(2.85), Inches(0.50),
                "2.48x Dummy\nmacro-F1 0.390", size=12, color=GRAY, align=PP_ALIGN.CENTER)

    # native clustered bar chart
    data = CategoryChartData()
    data.categories = ["Dummy", "LR", "kNN", "MLP", "RF"]
    data.add_series("location", (0.195, 0.291, 0.414, 0.380, 0.389))
    data.add_series("weather", (0.195, 0.300, 0.298, 0.331, 0.326))
    data.add_series("both", (0.195, 0.369, 0.372, 0.451, 0.483))
    chart_frame = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.25), Inches(4.00), Inches(7.55), Inches(3.00),
        data,
    )
    chart = chart_frame.chart
    chart.has_legend = True
    chart.legend.include_in_layout = False
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.has_title = True
    chart.chart_title.text_frame.paragraphs[0].clear()
    run = chart.chart_title.text_frame.paragraphs[0].add_run()
    run.text = "Location beats weather; both wins except kNN"
    set_run(run, 12, NAVY, bold=True)
    plot = chart.plots[0]
    plot.gap_width = 80
    colors = [LOC_C, ACCENT, GREEN]
    for series, col in zip(chart.series, colors):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = col
    value_axis = chart.value_axis
    value_axis.has_major_gridlines = False
    value_axis.maximum_scale = 0.55
    value_axis.minimum_scale = 0
    chart.category_axis.has_major_gridlines = False

    add_textbox(s, Inches(8.00), Inches(4.05), Inches(4.95), Inches(0.34),
                "Takeaways", size=16, color=NAVY, bold=True)
    add_bullets(s, Inches(7.95), Inches(4.40), Inches(5.05), Inches(2.50), [
        "Location beats weather for kNN, MLP, and RF.",
        "Weather alone is weak (about 1.5-1.7x Dummy).",
        "kNN prefers location-only; extra weather looks like noise.",
        "RF on both is the frozen config for the rest of the team.",
    ], size=14, spacing=10)

    set_notes(s, (
        "Here is the main table. Location beats weather on its own. Weather alone is weak — "
        "about one and a half times the dummy. Putting them together wins for logistic "
        "regression, the neural net, and random forest. kNN is the exception: it prefers "
        "location only. Extra weather looks like noise for a distance model.\n\n"
        "The best model is random forest on location plus weather. AUPRC high is point four "
        "eight three. That is two point five times the dummy. Macro F1 is point three nine. "
        "That is the config we froze for the rest of the team."
    ))
    return s


def slide3(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header_bar(s, "Three findings that change how we model this", 3)

    cards = [
        (Inches(0.32), CREAM, "1. Accuracy is a trap",
         "Dummy accuracy = 80% (always predict Severity 2) with 0 recall on classes 3 and 4.\n\n"
         "No class_weight: RF AUPRC 0.541 but recall_4 collapses to 0.002.\n\n"
         "We keep balanced RF so rare high-impact crashes stay visible."),
        (Inches(4.52), BLUEG, "2. Time shift is real",
         "RF lift 2.48x (random) to 1.71x (temporal).\nAUPRC_high 0.483 to 0.148.\n\n"
         "High-impact share fell from about 30% (2016-19) to about 9% (2021-22).\n\n"
         "A random split overstates deployment performance."),
        (Inches(8.72), ROW_H, "3. Train vs val (both)",
         "LR     train 0.366    val 0.369\n"
         "MLP    train 0.468    val 0.451\n"
         "kNN    train 0.452    val 0.372\n"
         "RF     train 0.645    val 0.483\n\n"
         "RF overfits some, but still has the best val score. LR does not overfit; it underfits the rare classes."),
    ]
    for left, fill, title, body in cards:
        add_rect(s, left, Inches(1.05), Inches(4.05), Inches(2.85), fill, LINE)
        add_textbox(s, left + Inches(0.12), Inches(1.12), Inches(3.80), Inches(0.36),
                    title, size=15, color=NAVY, bold=True)
        add_textbox(s, left + Inches(0.12), Inches(1.48), Inches(3.80), Inches(2.30),
                    body, size=13, color=GRAY)

    add_rect(s, Inches(0.32), Inches(4.05), Inches(12.66), Inches(2.95), LIGHT, LINE)
    add_textbox(s, Inches(0.45), Inches(4.10), Inches(12.4), Inches(0.32),
                "Class-imbalance variants  |  RF, both, random val  |  AUPRC uses probabilities, so thresholds do not change it",
                size=13, color=NAVY, bold=True)

    headers = ["Variant", "AUPRC_high", "macro-F1", "recall_3", "recall_4", "What it means"]
    rows = [
        ["Balanced (frozen)", "0.483", "0.390", "0.654", "0.515", "Best operating point for rare-class recall"],
        ["No class_weight", "0.541", "0.316", "0.250", "0.002", "Better ranking; accuracy trap on class 4"],
        ["Undersample class 2", "0.519", "0.363", "0.740", "0.071", "Helps 3, still misses 4"],
        ["Threshold 0.30 on P(high)", "0.483", "0.268", "0.834", "0.603", "Same ranking; more 3/4 predicted"],
    ]
    add_table(
        s, Inches(0.45), Inches(4.46), Inches(12.40), Inches(2.40),
        headers, rows,
        col_widths=[Inches(2.55), Inches(1.45), Inches(1.35), Inches(1.30), Inches(1.30), Inches(4.45)],
        highlight_row=0,
    )

    set_notes(s, (
        "Three findings change how we should talk about this.\n\n"
        "One. The accuracy trap is real. If we turn class weights off, random forest AUPRC "
        "actually goes up, to point five four one. But recall on severity four collapses to "
        "zero. So we keep the balanced forest.\n\n"
        "Two. Time is not like a random split. Train on twenty sixteen through nineteen, test "
        "on twenty twenty-one and twenty-two, and lift falls from two point five times to one "
        "point seven times. High-impact share dropped from about thirty percent to about nine "
        "percent. If we quote one number on Thursday, it should be the temporal one.\n\n"
        "Three. Logistic regression does not overfit — train and val AUPRC are the same. The "
        "forest overfits some: train point six five, val point four eight. It still wins on validation."
    ))
    return s


def slide4(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header_bar(s, "Vs. existing work  —  and we are on track", 4)

    add_rect(s, Inches(0.32), Inches(1.08), Inches(6.30), Inches(2.85), LIGHT, LINE)
    add_textbox(s, Inches(0.48), Inches(1.16), Inches(6.00), Inches(0.40),
                "How this differs from typical US-Accidents papers",
                size=15, color=NAVY, bold=True)
    add_textbox(s, Inches(0.48), Inches(1.58), Inches(6.00), Inches(2.20),
                "Moosavi et al. (2019) released the dataset. A large follow-up literature "
                "(and most Kaggle notebooks) reports 80-90% accuracy with RF/XGBoost while "
                "using Distance(mi), duration, and often the crash description — features "
                "recorded after impact that literally define Severity in this data.\n\n"
                "We strip that leakage. Report-time location + weather only. We score AUPRC "
                "against a Dummy floor, not raw accuracy.",
                size=13, color=GRAY)

    add_rect(s, Inches(6.80), Inches(1.08), Inches(6.18), Inches(2.85), ROW_H, LINE)
    add_textbox(s, Inches(6.96), Inches(1.16), Inches(5.88), Inches(0.40),
                "Our baseline vs that literature", size=15, color=NAVY, bold=True)
    add_textbox(s, Inches(6.96), Inches(1.58), Inches(5.88), Inches(2.20),
                "Dummy already gets about 80% accuracy.\n\n"
                "A 0.483 AUPRC_high (2.48x Dummy) is a real ranking signal from place and "
                "weather — not a restatement of how long the road was closed.\n\n"
                "Temporal lift 1.71x is the number that should be compared to a deployed "
                "system, not 2.48x.",
                size=13, color=GRAY)

    add_rect(s, Inches(0.32), Inches(4.10), Inches(12.66), Inches(2.88), LIGHT, LINE)
    add_textbox(s, Inches(0.48), Inches(4.18), Inches(12.3), Inches(0.36),
                "Project status — on track for the locked test on Dec 9",
                size=16, color=NAVY, bold=True)

    # timeline line
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.05), Inches(5.18), Inches(11.15), Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()

    milestones = [
        (Inches(1.05), GREEN, "Done", "RQ1 ladder\nRF frozen in\nbest_configs.py"),
        (Inches(3.55), GREEN, "Done", "7.7M parquet ready\n(7,728,394 rows,\nunused for tuning)"),
        (Inches(6.05), ACCENT, "This week", "Full-file rerun\nof frozen RF /\nLR / MLP"),
        (Inches(8.45), NAVY, "RQ2 / RQ3", "Transfer gaps\n+ which features\nactually matter"),
        (Inches(10.85), GOLD, "Dec 9", "Unlock test ONCE.\n2023 and\nGA / OH / AZ / NJ"),
    ]
    for left, col, tag, body in milestones:
        oval = s.shapes.add_shape(MSO_SHAPE.OVAL, left + Inches(0.78), Inches(5.08), Inches(0.26), Inches(0.26))
        oval.fill.solid()
        oval.fill.fore_color.rgb = col
        oval.line.fill.background()
        add_textbox(s, left, Inches(4.62), Inches(1.90), Inches(0.40),
                    tag, size=13, color=col, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s, left, Inches(5.42), Inches(1.95), Inches(1.35),
                    body, size=12, color=GRAY, align=PP_ALIGN.CENTER)

    set_notes(s, (
        "How does this compare to existing work? Moosavi and coauthors released this dataset "
        "in twenty nineteen. A lot of follow-up work, and most Kaggle notebooks, report eighty "
        "to ninety percent accuracy with random forests or XGBoost. They usually include "
        "distance and duration. Those features leak the label. Dummy already gets eighty "
        "percent, so that literature is not a fair bar.\n\n"
        "What we are showing is different: a two-and-a-half-times lift over dummy from place "
        "and weather only, and a more honest one-point-seven times lift when we move forward "
        "in time.\n\n"
        "We are on track. The forest is frozen. The full seven point seven million row file is "
        "already converted to parquet. This week we rerun the frozen models on the full file. "
        "Then transfer and feature work. On December ninth we unlock the test set once — twenty "
        "twenty-three and those four states — and we do not touch it before that."
    ))
    return s


def main():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    slide1(prs)
    slide2(prs)
    slide3(prs)
    slide4(prs)
    prs.core_properties.title = "CS 334 Preliminary Results — Accident Severity"
    prs.core_properties.author = "Vivian Cao, Justin Han, Michael Hu"
    prs.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
