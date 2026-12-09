"""Figures for the AITA jury deck. All numbers are real, read from the experiment records (aggregates only).
Run with a python that has matplotlib:  python presentation/make_figs.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT / "experiments/2026-12-09_1527_aita-tree-v1-followup/results/analyze_random4.json"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9aa0a6"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 20, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})
CEILING = 0.93  # split-half noise ceiling on Spearman(predicted H, real H); papers/notes/SYNTHESIS.md


def save(fig, name):
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / f"{name}.svg")
    fig.savefig(HERE / f"{name}.png", dpi=80)
    plt.close(fig)
    print("wrote", name)


d = json.load(open(A))
c_real = d["real"]["all_commenters"]["contestedness"]
c_rand = d["random"]["all_commenters"]["contestedness"]
rows = [  # (label, [est, lo, hi], colour), top to bottom
    ("One voice's own uncertainty", c_real["root entropy (MaxProb-style baseline)"]["spearman_vs_real_H"], GRAY),
    ("Disagreement between\nreal voices", c_real["between-voice MI"]["spearman_vs_real_H"], BLUE),
    ("Disagreement between\nrandom-group voices", c_rand["between-voice MI"]["spearman_vs_real_H"], ORANGE),
]


def headline(name, xmax, show_ceiling):
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, (e, lo, hi), col) in zip(ys, rows):
        ax.barh(y, e, height=0.55, color=col, zorder=3)
        ax.plot([lo, hi], [y, y], color=TEXT, lw=2.2, zorder=4)
        ax.text(max(e, hi, 0) + xmax * 0.015, y, f"{e:+.2f}", va="center", fontsize=22, color=TEXT)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlim(-0.12, xmax)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Rank correlation with how much real commenters disagree")
    if show_ceiling:
        ax.axvline(CEILING, color=TEXT, lw=2, ls="--")
        ax.text(CEILING - 0.01, len(rows) - 0.55, "noise ceiling 0.93\n(half the crowd\npredicting the\nother half)",
                ha="right", va="top", fontsize=16, color=TEXT2)
    fig.text(0.99, 0.01, "2,000 r/AmItheAsshole posts, all commenters; bars: estimate, lines: 95% bootstrap CI; "
             "random control matched at 4 voices", ha="right", va="bottom", fontsize=13, color=TEXT2)
    save(fig, name)


headline("fig_headline", 0.26, False)
headline("fig_ceiling", 1.0, True)
