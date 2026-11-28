"""
make_figures.py — Paper figures from experiments/results/*.json.

Usage:
    python experiments/make_figures.py      # writes experiments/figures/*.png
"""

import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
LANGS = ["EN", "HI", "TA", "AS", "ZH"]
NAMES = {"EN": "English", "HI": "Hindi", "TA": "Tamil", "AS": "Assamese", "ZH": "Chinese"}
SERIES = [("baseline_rules_only", "Rules only (no model)", "#2a78d6"),
          ("v2model_offsets", "BhashaSRL-ZS (zero-shot)", "#eb6834"),
          ("v3model_offsets", "BhashaSRL-FS (few-shot)", "#1baf7a")]
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e3de"


def load(name):
    with open(os.path.join(RES, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def ci(vals, b=2000, seed=13):
    rng = random.Random(seed)
    n = len(vals)
    s = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return s[int(0.025 * b)], s[int(0.975 * b) - 1]


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def by_language(metric, fname, ylabel):
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    width = 0.26
    for k, (cfg, label, color) in enumerate(SERIES):
        rows = load(cfg)
        xs, ys, lo, hi = [], [], [], []
        for i, lang in enumerate(LANGS):
            vals = [float(r[metric]) for r in rows if r["lang"] == lang]
            m = sum(vals) / len(vals)
            a, b = ci(vals)
            xs.append(i + (k - 1) * (width + 0.02))
            ys.append(m)
            lo.append(m - a)
            hi.append(b - m)
        ax.bar(xs, ys, width, color=color, label=label, edgecolor="white", linewidth=1)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for x, y in zip(xs, ys):
            ax.text(x, 0.02, f"{y:.2f}", ha="center", va="bottom", rotation=90,
                    fontsize=6.5, color="white")
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([NAMES[l] for l in LANGS], color=INK, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    by_language("lenient", "fig_accuracy_by_language.png", "Answer accuracy (lenient match)")
    by_language("em", "fig_em_by_language.png", "Exact match")
    learning_curve()
    replay_and_llm()
    role_heatmap()
    model_family()
    metrics_by_system()


def bar_labels(ax, xs, ys, fmt="{:.2f}"):
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.015, fmt.format(y), ha="center", va="bottom", fontsize=6.5, color=INK)


def replay_and_llm():
    """(a) English replay in joint training; (b) fine-tuned XLM-R against a prompted 7B LLM."""
    import statistics
    joint = load("joint_summary")
    few = load("fewshot_summary")
    llm = load("llm_srl_summary")
    llm2 = load("llm_recent_srl_summary")
    f1 = lambda r: r["without_V"]["f1"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=300, gridspec_kw={"width_ratios": [1, 1.25]})

    langs = [("en", "English"), ("hi", "Hindi"), ("ta", "Tamil"), ("zh", "Chinese")]
    width = 0.36
    for k, (name, label, color) in enumerate((("joint", "Joint (HI+TA+ZH)", "#2a78d6"),
                                              ("joint_en", "Joint + 10k English", "#1baf7a"))):
        runs = [joint[f"{name}_{s}"] for s in (13, 42, 87)]
        vals = [[f1(r["ewt_all_predicates"]) if l == "en" else f1(r[l]["all"]) for r in runs]
                for l, _ in langs]
        xs = [i + (k - 0.5) * (width + 0.02) for i in range(len(langs))]
        ys = [statistics.mean(v) for v in vals]
        a.bar(xs, ys, width, color=color, label=label, edgecolor="white", linewidth=1)
        a.errorbar(xs, ys, yerr=[statistics.stdev(v) for v in vals], fmt="none", ecolor=INK,
                   elinewidth=0.8, capsize=2)
        bar_labels(a, xs, ys)
    a.set_xticks(range(len(langs)))
    a.set_xticklabels([n for _, n in langs], color=INK, fontsize=8)
    a.set_ylim(0, 1.12)
    a.set_ylabel("Argument F1 (without V)", color=INK, fontsize=8.5)
    a.set_title("(a) English replay", color=INK, fontsize=9, loc="left")
    style(a)
    a.legend(frameon=False, fontsize=7, loc="upper right", labelcolor=INK)

    tl = [("hi", "Hindi"), ("ta", "Tamil"), ("zh", "Chinese")]
    curve = lambda l, n: statistics.mean(f1(r["all"]) for r in few["curve"]
                                         if r["lang"] == l and r["sentences"] == n)
    series = [
        ("Qwen2.5-7B, 5 examples", "#a8a69e", [f1(llm[f"{l}_k5"]["all"]) for l, _ in tl]),
        ("Qwen3.5-9B, 5 examples", "#78766f", [f1(llm2[f"{l}_k5"]["all"]) for l, _ in tl]),
        ("BhashaSRL-PM, zero-shot", "#8ab6ea", [f1(few["zero_shot"][l]["all"]) for l, _ in tl]),
        ("BhashaSRL-PM, 100 sentences", "#4f94e0", [curve(l, 100) for l, _ in tl]),
        ("BhashaSRL-Joint", "#1d5fae",
         [statistics.mean(f1(joint[f"joint_{s}"][l]["all"]) for s in (13, 42, 87)) for l, _ in tl]),
    ]
    width = 0.16
    for k, (label, color, ys) in enumerate(series):
        xs = [i + (k - 2) * (width + 0.01) for i in range(len(tl))]
        b.bar(xs, ys, width, color=color, label=label, edgecolor="white", linewidth=0.8)
        bar_labels(b, xs, ys)
    b.set_xticks(range(len(tl)))
    b.set_xticklabels([n for _, n in tl], color=INK, fontsize=8)
    b.set_ylim(0, 1.12)
    b.set_title("(b) Fine-tuned XLM-R vs prompted LLMs", color=INK, fontsize=9, loc="left")
    style(b)
    b.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_replay_llm.png"), bbox_inches="tight")
    plt.close(fig)


def role_heatmap():
    """QA lenient accuracy of BhashaSRL-FS by role and language."""
    from matplotlib.colors import LinearSegmentedColormap
    rows = load("v3model_offsets")
    roles = ["ARG0", "ARG1", "ARG2", "ARGM-LOC", "ARGM-TMP", "ARGM-MNR", "ARGM-CAU", "ARGM-PRP"]
    grid = [[sum(r["lenient"] for r in rows if r["role"] == ro and r["lang"] == l) /
             max(1, sum(1 for r in rows if r["role"] == ro and r["lang"] == l)) for l in LANGS]
            for ro in roles]
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#a9c9f0", "#4f94e0", "#1d5fae", "#0d3a73"])
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=300)
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([NAMES[l] for l in LANGS], color=INK, fontsize=8)
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles, color=INK, fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(LANGS))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(roles))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb.outline.set_visible(False)
    cb.set_label("Lenient accuracy", color=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_role_heatmap.png"), bbox_inches="tight")
    plt.close(fig)


def learning_curve():
    """Argument F1 (without V) on UP 2.0 test against the number of training sentences."""
    import statistics
    d = load("fewshot_summary")
    f1 = lambda r: r["all"]["without_V"]["f1"]
    steps = ["0", "100", "300", "1,000", "all"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=300)
    for lang, label, color in (("hi", "Hindi", "#2a78d6"), ("zh", "Chinese", "#1baf7a"),
                               ("ta", "Tamil", "#eb6834")):
        rows = [r for r in d["curve"] if r["lang"] == lang]
        sizes = sorted({r["sentences"] for r in rows})
        xs, ys, sd = [0], [f1(d["zero_shot"][lang])], [0]
        for k in sizes:
            v = [f1(r) for r in rows if r["sentences"] == k]
            xs.append(steps.index(f"{k:,}") if f"{k:,}" in steps else 4)
            ys.append(statistics.mean(v))
            sd.append(statistics.stdev(v))
        ax.errorbar(xs, ys, yerr=sd, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", capsize=2, label=label)
        nudge = {"hi": 0.025, "zh": -0.025}.get(lang, 0)  # Hindi and Chinese end close together
        ax.text(xs[-1] + 0.12, ys[-1] + nudge, f"{label} {ys[-1]:.2f}", color=INK, fontsize=8,
                va="center")
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, color=INK, fontsize=9)
    ax.set_xlim(-0.3, 4.9)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("Target-language training sentences (UP 2.0 train)", color=INK, fontsize=9)
    ax.set_ylabel("Argument F1 (without V)", color=INK, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.12), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_learning_curve.png"), bbox_inches="tight")
    plt.close(fig)


def _box(ax, x, y, w, h, fc, ec, lw=1.2, r=0.08):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def _arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=0, shrinkB=0))


def model_family():
    """How the BhashaSRL variants are derived from one another."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.1)
    ax.axis("off")
    BASE, OURS, BL = "#f1f0ec", "#eef4fc", "#fbf7ee"

    def node(x, y, title, sub, fc, ec, w=2.3, h=0.8):
        _box(ax, x, y, w, h, fc, ec)
        ax.text(x + w / 2, y + h - 0.26, title, fontsize=7.8, weight="bold", color=INK,
                ha="center", va="center")
        ax.text(x + w / 2, y + 0.24, sub, fontsize=6.4, color=MUTED, ha="center", va="center")
        return (x, y, w, h)

    def edge(a, b, label=""):
        x0, y0 = a[0] + a[2], a[1] + a[3] / 2
        x1, y1 = b[0], b[1] + b[3] / 2
        xm = x0 + 0.2  # branch close to the source; labels sit on the final segment
        ax.plot([x0, xm, xm], [y0, y0, y1], color=MUTED, lw=1.0, solid_capstyle="butt")
        _arrow(ax, xm, y1, x1, y1)
        if label:
            ax.text((xm + x1) / 2, y1 + 0.07, label, fontsize=6.2, color=INK, ha="center",
                    va="bottom", linespacing=1.15)

    xlmr = node(0.05, 3.0, "XLM-R-base", "pretrained, 100 languages", BASE, "#8a887f")
    mbert = node(0.05, 0.2, "mBERT-base", "pretrained, 104 languages", BASE, "#8a887f")
    zs = node(3.6, 4.85, "BhashaSRL-ZS", "zero-shot, 43 labels", OURS, "#2a78d6")
    pm = node(3.6, 2.15, "BhashaSRL-PM", "marked input: <p> led </p>", OURS, "#2a78d6")
    mz = node(3.6, 0.2, "mBERT-ZS", "baseline, 15 labels", BL, "#c9a44a")
    fs = node(7.65, 4.85, "BhashaSRL-FS", "85 labels (B- and I-)", OURS, "#2a78d6")
    ctrl = node(7.65, 3.75, "Control", "same recipe, no target data", BL, "#c9a44a")
    k = node(7.65, 2.65, "BhashaSRL-PM (k)", "k = 100, 300, 1,000, all", OURS, "#2a78d6")
    jt = node(7.65, 1.55, "BhashaSRL-Joint", "UP 2.0 HI + TA + ZH", OURS, "#2a78d6")
    je = node(7.65, 0.45, "BhashaSRL-Joint+EN", "+ 10k English instances", OURS, "#2a78d6")

    edge(xlmr, zs, "EWT,\nfirst predicate")
    edge(xlmr, pm, "EWT,\nall predicates")
    edge(mbert, mz, "EWT")
    edge(zs, fs, "+ 20 TA + 20 AS\nsentences")
    edge(zs, ctrl, "EWT only")
    edge(pm, k, "k sentences,\none language")
    edge(pm, jt, "all HI, TA, ZH\ntraining data")
    edge(pm, je, "same + 10k\nEWT instances")
    for fc, ec, lab, xx in ((BASE, "#8a887f", "Pretrained encoder", 0.1),
                            (OURS, "#2a78d6", "BhashaSRL variant", 2.7),
                            (BL, "#c9a44a", "Baseline or control", 5.3)):
        _box(ax, xx, 5.85, 0.3, 0.2, fc, ec, lw=1.0, r=0.03)
        ax.text(xx + 0.4, 5.95, lab, fontsize=7, color=INK, va="center")
    fig.savefig(os.path.join(FIG, "fig_model_family.png"), bbox_inches="tight")
    plt.close(fig)


def metrics_by_system():
    """Lenient match, exact match and token F1 on the QA set for each system."""
    systems = [("baseline_whole_sentence", "Copy input"), ("baseline_rules_only", "Rules only"),
               ("baseline_translate_test", "Translate-test"), ("baseline_llm", "Qwen2.5-7B"),
               ("baseline_llm_recent", "Qwen3.5-9B"),
               ("v2model_offsets", "BhashaSRL-ZS"), ("v3model_offsets", "BhashaSRL-FS")]
    metrics = [("lenient", "Lenient", "#2a78d6"), ("em", "Exact match", "#eb6834"),
               ("f1", "Token F1", "#1baf7a")]
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=300)
    width = 0.26
    for k, (m, label, color) in enumerate(metrics):
        xs, ys = [], []
        for i, (f, _) in enumerate(systems):
            rows = load(f)
            xs.append(i + (k - 1) * (width + 0.02))
            ys.append(sum(float(r[m]) for r in rows) / len(rows))
        ax.bar(xs, ys, width, color=color, label=label, edgecolor="white", linewidth=1)
        bar_labels(ax, xs, ys)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([n for _, n in systems], color=INK, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on the 1,000-case QA set", color=INK, fontsize=8.5)
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12),
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_metrics_by_system.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
