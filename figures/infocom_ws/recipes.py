"""The recipes of the workshop paper: two figures and five tables, and the table of what was published (workshop step I-17).

One recipe for each item of the figure plan, experiments/infocom_ws/manuscript/figure_plan.json.
A recipe is a function of the reduction and of nothing else: it is handed metrics.json, the
ledger and the published figures as objects, opens no file, and returns the rows of its data
table and the LaTeX of its table, in the column order of the draft of 2026-12-14. Run twice on
one reduction it returns the same rows and the same text. scripts/ws_reduce.py writes what a
recipe returns, with a record figure/v1, and refuses a recipe that names a raw record.

Figure 1 is drawn outside the tree and has no recipe: it measures nothing. Figure 2 is drawn
by draw_figure_2 from the rows of its recipe, with matplotlib, in a width of 7.16 inches.

A number is printed as the tables of the draft print it. A cell that the reduction did not
form is printed as two dashes, and never as a value of the draft. ASCII only.
"""

CELLS = ("20", "100")
PATTERNS = (("full", "Full"), ("full_inner", "Full / inner"), ("full_skip2", "Missing slot"), ("inner", "Inner only"),
            ("low_high", "Low / high"), ("narrow", "Narrow"), ("inner_skip1", "Inner, missing slot"), ("random", "Random"))
SEEN = ("full", "full_inner", "full_skip2", "inner")
SOURCES = (("pusch_dmrs", "PUSCH DM-RS"), ("srs", "SRS"), ("pucch_dmrs", "PUCCH DM-RS"), ("ssb", "SSB"),
           ("pdcch_dmrs", "PDCCH DM-RS"), ("csi_rs", "CSI-RS"), ("prs", "PRS"), ("pdsch_dmrs", "PDSCH DM-RS"))
WINDOWS = ("p1", "p2", "p4", "p8", "p8s1")
DETECTORS = (("energy", "Energy"), ("nearest", "Nearest energy"), ("delay", "Delay ratio"), ("cnn", "CNN"))
MODELS = (("cnn", "Single-allocation CNN"), ("gru_none", "GRU, context zeroed"), ("gru_ctx", "GRU, mask/time/state"))
SPARK_ROWS = (("mps", "T1", "MPS T1"), ("mps", "F1", "MPS F1"), ("mps", "T4", "MPS T4"), ("mps", "F4", "MPS F4"),
              ("prio", "T1", "Priority T1"), ("prio", "F4", "Priority F4"), ("pct", "T1", "50\\% T1"),
              ("pct", "F4", "50\\% F4"), ("slice", "T1", "Slice T1"), ("slice", "F4", "Slice F4"))
STATION_ROWS = (("mps", "T1", "MPS T1"), ("mps", "F1", "MPS F1"), ("mps", "F4", "MPS F4"), ("slice", "T1", "Slice T1"),
                ("slice", "F4", "Slice F4"), ("mig", "T1", "MIG T1"), ("mig", "F1", "MIG F1"), ("mig", "F4", "MIG F4"))
COLUMNS = ("s20", "g20", "g100")
DASH = "--"
# Two hues that stay apart under the common colour deficiencies, each with a marker of its own, and two neutral
# steps for a median beside a tail: checked with the validator of the charting method on 2026-12-14.
COLOURS = {"20": "#1f6fb2", "100": "#c2570c", "median": "#b4bac4", "p99": "#3a4354", "ink": "#222222", "grid": "#d9d9d9"}
MARKERS = {"20": "o", "100": "^"}
WIDTH_IN, HEIGHT_IN = 7.16, 2.2


def number(metrics, key):
    return (metrics.get("numbers") or {}).get(key) or {}


def value(metrics, key, name="value"):
    return number(metrics, key).get(name)


def count(found):
    """A count as the draft prints it, 1,152, a range of counts, or two dashes."""
    if found is None:
        return DASH
    if isinstance(found, (list, tuple)):
        if None in found:
            return DASH
        return count(found[0]) if found[0] == found[1] else f"{count(found[0])}--{count(found[1])}"
    return f"{int(round(found)):,}"


def fixed(found, places=1, lead=True):
    """A value with some places, a range of them, or two dashes. Without its leading zero where the draft prints none."""
    if found is None:
        return DASH
    if isinstance(found, (list, tuple)):
        if None in found:
            return DASH
        return fixed(found[0], places, lead) if found[0] == found[1] else f"{fixed(found[0], places, lead)}--{fixed(found[1], places, lead)}"
    text = f"{found:.{places}f}"
    if not lead and text.startswith("0."):
        text = text[1:]
    return text


def tabular(columns, head, rows, caption, label, star=False):
    """A table of the paper as LaTeX: its caption above it, as the draft sets its tables."""
    env = "table*" if star else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{columns}}}", "\\toprule"]
    lines += head + ["\\midrule"]
    lines += rows
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Table I
def table_1(metrics, ledger=None, published=None):
    of = next((number(metrics, f"T1.{c}.o2.o2").get("of") for c in CELLS if number(metrics, f"T1.{c}.o2.o2").get("of")), None)
    rows, data = [], [["cell_mhz", "trained_on", "tested_on", "held_out_detected_median", "of", "validation_detected_median",
                       "draft", "area_under_curve_median", "alerts_median", "reported_by", "verdict"]]
    for train in ("o0", "o2", "o3"):
        cells = []
        for c in CELLS:
            for test in ("o0", "o2", "o3"):
                found = number(metrics, f"T1.{c}.{train}.{test}")
                area = (found.get("auc") or {}).get("median")
                by_area = found.get("reported_by") == "area_under_curve"
                cells.append(fixed(area, 4, lead=False) + "$^{a}$" if by_area and area is not None else count(found.get("value")))
                data.append([c, train, test, found.get("value"), found.get("of"), found.get("validation"), found.get("draft"),
                             area, (found.get("alerts") or {}).get("median"), found.get("reported_by"), found.get("verdict")])
        rows.append(f"{train.upper()} & " + " & ".join(cells) + " \\\\")
    alerts = value(metrics, "T1.alerts.o2o3")
    noted = any("$^{a}$" in row for row in rows)
    caption = (f"CNN stage-transfer TP out of {count(of)} held-out positives: median across three seeds. Thresholds are frozen "
               f"on validation negatives at a 1\\% FA target; measured alerts on O2/O3 are {count(alerts)} of {count(of)}."
               + (" $^{a}$O0 test scores tie at their thresholds, so these cells state ROC-AUC." if noted else ""))
    head = ["& \\multicolumn{3}{c}{20\\,MHz: test stage} & \\multicolumn{3}{c}{100\\,MHz: test stage} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Train & O0 & O2 & O3 & O0 & O2 & O3 \\\\"]
    return {"tex": tabular("lrrrrrr", head, rows, caption, "tab:stage"), "rows": data}


# ---------------------------------------------------------------- Table II
def table_2(metrics, ledger=None, published=None):
    rows, data = [], [["source", "span_20_mhz", "span_100_mhz", "tp_20", "tp_100", "fa_20", "fa_100", "n", "validation_tp_20",
                       "validation_tp_100", "draft_tp_20", "draft_tp_100"]]
    for name, word in SOURCES:
        tp = [number(metrics, f"T2.{name}.tp{c}") for c in CELLS]
        fa = [number(metrics, f"T2.{name}.fa{c}") for c in CELLS]
        ledger_numbers = {item["key"]: item["draft"] for entry in (ledger or {}).get("entries", []) if entry["id"] == "T2"
                          for item in entry["numbers"]}
        span = [ledger_numbers.get(f"T2.{name}.span{c}") for c in CELLS]
        of = tp[0].get("of") or tp[1].get("of")
        alerts = "/".join(count(item.get("value")) for item in fa)
        rows.append(f"{word} & {fixed(span[0], 2)} / {fixed(span[1], 2)} & {count(tp[0].get('value'))} & "
                    f"{count(tp[1].get('value'))} & {alerts} of {count(of)} \\\\")
        data.append([name, span[0], span[1], tp[0].get("value"), tp[1].get("value"), fa[0].get("value"), fa[1].get("value"),
                     of, tp[0].get("validation"), tp[1].get("validation"), tp[0].get("draft"), tp[1].get("draft")])
    caption = ("Reference-signal sensing at nominal 40\\,ms on held-out trajectories. TP is out of $n$ positives; FA is the "
               "measured alerts at 20/100\\,MHz out of $n$ negatives, at thresholds frozen on validation. Separately "
               "calibrated, unpaired sets; bandwidth/source differences are descriptive.")
    head = ["Source & Span (MHz) 20 / 100 & TP20 & TP100 & FA20/100 of $n$ \\\\"]
    return {"tex": tabular("lcrrr", head, rows, caption, "tab:sources"), "rows": data}


# ---------------------------------------------------------------- Table III
def table_3(metrics, ledger=None, published=None):
    data = [["part", "row", "t_ms", "samples", "n", "alerts", "o2_20", "o3_20", "o2_100", "o3_100", "templates", "tp_20",
             "tp_100"]]
    upper = []
    for tag in WINDOWS:
        found = {f"{arm}.{c}": number(metrics, f"T3A.{tag}.{arm}.{c}") for c in CELLS for arm in ("o2", "o3")}
        n, f = value(metrics, f"T3A.{tag}.n"), value(metrics, f"T3A.{tag}.f")
        upper.append(f"{fixed(value(metrics, f'T3A.{tag}.t_ms'), 2)} & {count(value(metrics, f'T3A.{tag}.samples'))} & "
                     f"{count(n)}/{count(f)} & {count(found['o2.20'].get('value'))} / {count(found['o3.20'].get('value'))} & "
                     f"{count(found['o2.100'].get('value'))} / {count(found['o3.100'].get('value'))} \\\\")
        data.append(["A", tag, value(metrics, f"T3A.{tag}.t_ms"), value(metrics, f"T3A.{tag}.samples"), n, f]
                    + [found[key].get("value") for key in ("o2.20", "o3.20", "o2.100", "o3.100")] + [None, None, None])
    lower = []
    for name, word in DETECTORS:
        tp = [value(metrics, f"T3B.{name}.tp{c}") for c in CELLS]
        templates = value(metrics, f"T3B.{name}.templates")
        lower.append(f"{word} & {count(templates)} & {count(tp[0])} & {count(tp[1])} \\\\")
        data.append(["B", name, None, None, value(metrics, "T3B.n"), value(metrics, "T3B.alerts"), None, None, None, None,
                     templates, tp[0], tp[1]])
    n, alerts = value(metrics, "T3B.n"), value(metrics, "T3B.alerts")
    caption = ("Classical ablations on held-out trajectories. (A) Matched windows at thresholds frozen at an FA rate of 5/144 "
               "on validation; $n/f$: windows per class / measured alerts. (B) One-period O3, "
               f"{count(n)} windows per class, {count(alerts)} measured alerts; CNN ranges span three seeds. Training-only "
               "templates are selected from the observation alone.")
    tex = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", "\\label{tab:classical}",
           "\\begin{minipage}[t]{0.56\\linewidth}\\centering", "A. Acquisition and sample density\\\\[2pt]",
           "\\begin{tabular}{rrrcc}", "\\toprule", "& & & \\multicolumn{2}{c}{TP: O2 / O3} \\\\", "\\cmidrule(lr){4-5}",
           "$T$ (ms) & Samples & $n/f$ & 20\\,MHz & 100\\,MHz \\\\", "\\midrule"] + upper + [
           "\\bottomrule", "\\end{tabular}", "\\end{minipage}\\hfill", "\\begin{minipage}[t]{0.42\\linewidth}\\centering",
           "B. Background and decision rule\\\\[2pt]", "\\begin{tabular}{lrrr}", "\\toprule",
           "Detector & Templates & TP20 & TP100 \\\\", "\\midrule"] + lower + [
           "\\bottomrule", "\\end{tabular}", "\\end{minipage}", "\\end{table*}"]
    return {"tex": "\n".join(tex) + "\n", "rows": data}


# ---------------------------------------------------------------- Table IV
def table_4(metrics, ledger=None, published=None):
    table = (metrics.get("blocks") or {}).get("table_4") or {}
    data = [["block", "model", "cell_mhz", "tp_least", "tp_most", "fa_least", "fa_most", "auc_least", "auc_most", "of"]]
    blocks, of = [], None
    for scope, word in (("seen", "Four seen patterns"), ("held", "Four held-out patterns")):
        lines = [f"\\multicolumn{{7}}{{l}}{{\\emph{{{word}}}}} \\\\"]
        for model, name in MODELS:
            cells = []
            for c in CELLS:
                item = table.get(f"{model}.{c}.{scope}") or {}
                of = item.get("of") or of
                cells += [count(item.get("tp")), count(item.get("fa")), fixed(item.get("auc"), 4, lead=False)]
                data.append([scope, model, c] + list(item.get("tp") or [None, None]) + list(item.get("fa") or [None, None])
                            + list(item.get("auc") or [None, None]) + [item.get("of")])
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        blocks.append(lines)
    caption = (f"Allocation patterns on held-out trajectories: {count(of)} windows per class in each block, three-seed "
               "ranges, measured alerts at thresholds frozen on validation. CNN training/threshold use full allocation; "
               "GRUs use the four seen patterns. Only the two GRU rows isolate explicit context.")
    head = ["& \\multicolumn{3}{c}{20\\,MHz} & \\multicolumn{3}{c}{100\\,MHz} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            "Model & TP & FA & AUC & TP & FA & AUC \\\\"]
    rows = blocks[0] + ["\\midrule"] + blocks[1]
    return {"tex": tabular("lrrrrrr", head, rows, caption, "tab:context", star=True), "rows": data}


# ---------------------------------------------------------------- Table V
def table_5(metrics, ledger=None, published=None):
    data = [["part", "policy_load", "column", "receiver_p99_us", "sensor_p99_us", "ratio_p99", "overlap_percent", "verdict"]]

    def cell_a(column, policy, load):
        rx, sn, ov = (number(metrics, f"T5A.{column}.{policy}.{load}.{what}") for what in ("rx", "sn", "ov"))
        if not rx and not sn:
            return DASH
        places = 1 if column == "s20" else 0
        data.append(["A", f"{policy} {load}", column, rx.get("value"), sn.get("value"), None, ov.get("value"), rx.get("verdict")])
        if rx.get("value") is None:
            return DASH
        overlap = ov.get("value")
        return f"{fixed(rx.get('value'), places)}/{fixed(sn.get('value'), places)}; " \
               f"{'0' if not overlap else fixed(overlap, 1)}"

    def cell_b(column, policy, load):
        ratio, ov = (number(metrics, f"T5B.{column}.{policy}.{load}.{what}") for what in ("ratio", "ov"))
        data.append(["B", f"{policy} {load}", column, None, None, ratio.get("value"), ov.get("value"), ratio.get("verdict")])
        if ratio.get("value") is None:
            return DASH
        overlap = ov.get("value")
        return f"{fixed(ratio.get('value'), 3)}; {'0' if not overlap else fixed(overlap, 1)}"
    upper = [f"{word} & " + " & ".join(cell_a(column, policy, load) for column in COLUMNS) + " \\\\"
             for policy, load, word in SPARK_ROWS]
    lower = [f"{word} & " + " & ".join(cell_b(column, policy, load) for column in COLUMNS) + " \\\\"
             for policy, load, word in STATION_ROWS]
    settings = value(metrics, "X5.settings")
    caption = (f"All {count(settings)} executed sharing settings. T/F: third/first UL slot; 1/4: submissions per window. "
               "(A) Concurrent receiver/sensor-pipeline p99 ($\\mu$s); overlap (\\%). (B) Receiver p99 / paired "
               "receiver-only p99; overlap (\\%). Zero overlap is a slack control; -- is unmeasured. Medians of three "
               "repetitions; extra submissions are load-only. Four static-SM MPS settings were blocked on GB10.")
    tex = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", "\\label{tab:sharing}",
           "\\begin{minipage}[t]{0.56\\linewidth}\\centering", "A. GB10: receiver/sensor p99; overlap\\\\[2pt]",
           "\\begin{tabular}{llll}", "\\toprule", "Policy/load & Staged 20 & gNB 20 & gNB 100 \\\\", "\\midrule"] + upper + [
           "\\bottomrule", "\\end{tabular}", "\\end{minipage}\\hfill", "\\begin{minipage}[t]{0.42\\linewidth}\\centering",
           "B. GB300: receiver p99 ratio; overlap\\\\[2pt]", "\\begin{tabular}{llll}", "\\toprule",
           "Policy/load & Staged 20 & gNB 20 & gNB 100 \\\\", "\\midrule"] + lower + [
           "\\bottomrule", "\\end{tabular}", "\\end{minipage}", "\\end{table*}"]
    return {"tex": "\n".join(tex) + "\n", "rows": data}


# ---------------------------------------------------------------- Figure 2
def figure_2(metrics, ledger=None, published=None):
    """Every value that Figure 2 draws, and the patterns that it does not draw beside them."""
    blocks = metrics.get("blocks") or {}
    drift, tail = blocks.get("figure_2ab") or {}, blocks.get("figure_2c") or {}
    data = [["panel", "row", "series", "quantity", "value", "least", "most", "n", "drawn", "by_seed_or_repetition"]]
    for pattern, word in PATTERNS:
        for c in CELLS:
            item = drift.get(f"{pattern}.{c}") or {}
            rate = item.get("false_alert_percent") or {}
            drawn = pattern in SEEN
            data.append(["a", word, f"{c} MHz", "false_alert_percent", rate.get("median"), rate.get("least"), rate.get("most"),
                         item.get("negatives"), drawn, " ".join(repr(part) for part in item.get("by_seed_false_alert_percent") or [])])
            areas = item.get("area_under_curve") or []
            data.append(["b", word, f"{c} MHz", "area_under_curve", sorted(areas)[(len(areas) - 1) // 2] if areas else None,
                         min(areas) if areas else None, max(areas) if areas else None, item.get("negatives"), drawn,
                         " ".join(repr(part) for part in areas)])
    for policy, word in (("slice", "Time slicing"), ("mps", "MPS"), ("mig", "MIG")):
        item = tail.get(policy) or {}
        # Drawn: one submission on the device, from its submission to the completion of its engine, which is the
        # quantity of the draft. Beside it and not drawn: the same submission to its decision.
        for mark, title, drawn in (("on_device", "submission_on_device_us", True),
                                   ("submission", "submission_to_decision_us", False)):
            samples = item.get(f"{mark}_samples") or []
            for quantity, name in (("median_us", f"{mark}_median_us"), ("p99_us", f"{mark}_p99_us")):
                held = item.get(name) or {}
                data.append(["c", word, quantity, title, held.get("value"), held.get("least"), held.get("most"),
                             sorted(samples)[(len(samples) - 1) // 2] if samples else None, drawn,
                             " ".join(repr(part) for part in held.get("by_repetition") or [])])
    negatives = next((row[7] for row in data[1:] if row[0] == "a" and row[7]), None)
    counts = "/".join(count(row[7]) for row in data[1:] if row[0] == "c" and row[2] == "p99_us" and row[8])
    caption = ("(a,b) Frozen CNN: four patterns, two bandwidths, three seeds, and "
               f"{count(negatives)} held-out windows/class/pattern. (a) Median markers and min--max ranges. (b) Seed points "
               "and observed ranges, not confidence intervals. Scores are offline; the live front end rejects inner-only "
               "histories and reports missing-slot gaps. (c) Original native CNN with scheduled 100\\,MHz GB300 gNB "
               "replaying its declared grant set, first-slot alignment, four submissions/window. Median/p99 submission "
               f"latencies, not end-to-end or recurrent timings; medians of three repetitions with min--max ranges, "
               f"$n$ = {counts} for time slicing/MPS/MIG.")
    tex = "\n".join(["\\begin{figure*}[t]", "\\centering", "\\includegraphics[width=\\textwidth]{figure_2.pdf}",
                     f"\\caption{{{caption}}}", "\\label{fig:drift}", "\\end{figure*}"]) + "\n"
    return {"tex": tex, "rows": data, "caption": caption}


def draw_figure_2(rows, path):
    """Figure 2 from the rows of its recipe, as a vector file. Returns the width and the height in inches."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "svg.hashsalt": "figure-2", "axes.unicode_minus": False})
    body = [dict(zip(rows[0], row)) for row in rows[1:]]
    drawn = [row for row in body if row["drawn"]]
    order = [word for _, word in PATTERNS if any(row["row"] == word for row in drawn if row["panel"] == "a")]
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    ink = COLOURS["ink"]
    offsets = {"20 MHz": 0.17, "100 MHz": -0.17}

    def place(word, series):
        return len(order) - 1 - order.index(word) + offsets[series]
    left, middle, right = axes
    floor = 0.0
    for row in (row for row in drawn if row["panel"] == "a" and row["value"] is not None):
        cell = row["series"].split()[0]
        y = place(row["row"], row["series"])
        left.plot([row["least"], row["most"]], [y, y], color=COLOURS[cell], linewidth=1.6, solid_capstyle="round", zorder=2)
        left.plot([row["value"]], [y], MARKERS[cell], color=COLOURS[cell], markersize=4.2, markeredgecolor="white",
                  markeredgewidth=0.5, zorder=3)
        near_edge = row["value"] > 40
        left.annotate(f"{row['value']:.2f}%" if row["value"] < 99.95 else "100%",
                      (row["least"] if near_edge else row["most"], y), xytext=(-5 if near_edge else 5, 0),
                      textcoords="offset points", va="center", ha="right" if near_edge else "left", fontsize=6, color=ink)
    # Linear below one percent and logarithmic above it: a rate of zero has a place, and 1 and 100 percent both read.
    left.set_xscale("symlog", linthresh=1.0, linscale=0.6)
    left.set_xlim(floor, 230)
    left.set_xticks([0, 1, 10, 100])
    left.set_xticklabels(["0", "1", "10", "100"])
    left.set_xticks([0.5, 2, 3, 4, 5, 6, 7, 8, 9, 20, 30, 40, 50, 60, 70, 80, 90], minor=True)
    left.set_xlabel("False-alert rate (%)")
    left.set_title("(a) Operating-point drift", fontsize=7.5, fontweight="bold", loc="left")
    lowest = 1.0
    for row in (row for row in drawn if row["panel"] == "b" and row["value"] is not None):
        cell = row["series"].split()[0]
        y = place(row["row"], row["series"])
        seeds = [float(part) for part in str(row["by_seed_or_repetition"]).split()]
        lowest = min([lowest] + seeds)
        middle.plot([row["least"], row["most"]], [y, y], color=COLOURS[cell], linewidth=0.9, zorder=2)
        middle.plot(seeds, [y] * len(seeds), MARKERS[cell], color=COLOURS[cell], markersize=3.6, markerfacecolor="white",
                    markeredgewidth=0.9, zorder=3)
    start = min(0.4, int(lowest * 10) / 10.0)
    middle.axvline(0.5, color=ink, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2.5)
    middle.annotate("Chance", (0.5, len(order) - 0.5), xytext=(3, 0), textcoords="offset points", fontsize=6, color=ink,
                    va="center")
    middle.set_xlim(start - 0.05, 1.03)
    middle.set_xticks([tick / 10.0 for tick in range(int(round(start * 10)), 11, 2)])
    middle.set_xlabel("ROC-AUC")
    middle.set_title("(b) Discrimination", fontsize=7.5, fontweight="bold", loc="left")
    for axis in (left, middle):
        axis.set_ylim(-0.6, len(order) - 0.2)
        axis.set_yticks(range(len(order)))
        axis.set_yticklabels(list(reversed(order)) if axis is left else [])
        axis.tick_params(axis="y", length=0)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=COLOURS["grid"], linewidth=0.4)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker=MARKERS[cell], color=COLOURS[cell], linewidth=1.2, markersize=4,
                          label=f"{cell} MHz") for cell in CELLS]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.36, 0.0), ncol=2, frameon=False, fontsize=6.5,
                  handlelength=1.8, columnspacing=1.6)
    policies = [word for word in ("Time slicing", "MPS", "MIG") if any(row["row"] == word for row in drawn if row["panel"] == "c")]
    longest = max([row["most"] or row["value"] or 0 for row in drawn if row["panel"] == "c"] + [1.0])
    for index, word in enumerate(policies):
        base = len(policies) - 1 - index
        for quantity, shift in (("median_us", 0.19), ("p99_us", -0.19)):
            row = next((row for row in drawn if row["panel"] == "c" and row["row"] == word and row["series"] == quantity), None)
            if row is None or row["value"] is None:
                continue
            colour = COLOURS["median" if quantity == "median_us" else "p99"]
            right.barh(base + shift, row["value"], height=0.34, color=colour, zorder=2)
            if row["least"] is not None and row["most"] is not None and row["most"] > row["least"]:
                right.plot([row["least"], row["most"]], [base + shift] * 2, color=ink, linewidth=0.7, zorder=3)
            right.annotate(f"{row['value']:.0f}", (max(row["most"] or row["value"], row["value"]), base + shift),
                           xytext=(3, 0), textcoords="offset points", va="center", fontsize=6, color=ink)
        samples = next((row["n"] for row in drawn if row["panel"] == "c" and row["row"] == word and row["n"]), None)
        policies[index] = f"{word}\n$n$ = {samples:,}" if samples else word
    right.set_yticks(range(len(policies)))
    right.set_yticklabels(list(reversed(policies)))
    right.set_ylim(-0.6, len(policies) - 0.2)
    right.set_xlim(0, longest * 1.22)
    right.set_xlabel("Submission latency ($\\mu$s)")
    right.set_title("(c) Isolation reduces\nthe sensing tail", fontsize=7.5, fontweight="bold", loc="left")
    right.tick_params(axis="y", length=0)
    right.set_axisbelow(True)
    right.grid(axis="x", color=COLOURS["grid"], linewidth=0.4)
    for side in ("top", "right", "left"):
        right.spines[side].set_visible(False)
    right.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOURS["median"], label="Median"),
                          plt.Rectangle((0, 0), 1, 1, color=COLOURS["p99"], label="p99")],
                 loc="lower center", bbox_to_anchor=(0.5, -0.47), ncol=2, frameon=False, fontsize=6.5, handlelength=1.0,
                 columnspacing=1.6)
    figure.subplots_adjust(left=0.105, right=0.985, top=0.84, bottom=0.27, wspace=0.36)
    figure.savefig(path, format=str(path).rsplit(".", 1)[-1], metadata={"CreationDate": None, "Creator": None,
                                                                         "Producer": None} if str(path).endswith(".pdf")
                   else {"Date": None, "Creator": None} if str(path).endswith(".svg") else None, dpi=220)
    plt.close(figure)
    return WIDTH_IN, HEIGHT_IN


# ---------------------------------------------------------------- measured and published
def published_table(metrics, ledger=None, published=None):
    """The table of what was published beside what this study measured. A published figure enters no finding."""
    data = [["id", "published", "where", "source", "read", "measured_here", "what_differs"]]
    rows = []
    for item in (published or {}).get("figures") or []:
        measured = item.get("measured") or ""
        for key in item.get("measured_keys") or []:
            found = value(metrics, key)
            measured += f" [{key} = {fixed(found, 1) if isinstance(found, float) else found}]"
        data.append([item["id"], item["published"], item["where"], item["source"], item["read"], measured, item["differs"]])
        rows.append(" & ".join(str(part).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
                               for part in (item["published"], item["where"], measured, item["differs"])) + " \\\\")
    head = ["Published & Where and how & Measured here & What differs \\\\"]
    caption = "Published figures beside the measurements of this study. A published figure is no target and enters no finding."
    return {"tex": tabular("p{0.22\\linewidth}p{0.22\\linewidth}p{0.26\\linewidth}p{0.22\\linewidth}", head, rows, caption,
                           "tab:published", star=True), "rows": data}


RECIPES = {"table_1": table_1, "table_2": table_2, "table_3": table_3, "table_4": table_4, "table_5": table_5,
           "figure_2": figure_2, "published": published_table}
