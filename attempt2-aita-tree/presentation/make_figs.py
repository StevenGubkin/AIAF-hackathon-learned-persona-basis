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
CEILING = 0.93  # split-half noise ceiling on Spearman(predicted H, real H); from noise_ceiling.py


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


# ---------- the tree we got (REAL: split records and leaf YTA rates) ----------
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

V1 = ROOT / "experiments/2026-12-09_1036_aita-tree-v1/results"
FU = ROOT / "experiments/2026-12-09_1527_aita-tree-v1-followup/results"
GREEN, DARK = "#1a7f37", "#191919"


def ci(g):
    e, lo, hi = g
    return f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def yta_colour(r, lo=0.15, hi=0.38):  # one blue hue, light = lenient, dark = harsh
    t = min(1, max(0, (r - lo) / (hi - lo)))
    c0, c1 = np.array([0xd6, 0xe6, 0xfa]) / 255, np.array([0x0b, 0x3d, 0x91]) / 255
    return tuple(c0 + (c1 - c0) * t), ("white" if t > 0.5 else DARK)


def box(ax, x, y, text, w=0.15, h=0.085, fc="white", tc=DARK, ec=DARK, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=ec, lw=1.8, ls=ls, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=15, color=tc, zorder=4, linespacing=1.2)


def draw_tree(ax, splits, leaf_yta, pos, title, kept_label):
    by = {s["node"]: s for s in splits}
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title(title, fontsize=20, loc="left", color=DARK, pad=10)
    leaves = [n for n in pos if n not in by or not by[n]["accepted"]]
    for n, (x, y) in pos.items():  # edges + split labels
        s = by.get(n)
        if s and s["accepted"]:
            kids = [k for k in pos if pos[k][1] < y and (k - 1) // 2 == n]
            for k in kids:
                ax.plot([x, pos[k][0]], [y - 0.045, pos[k][1] + 0.045], color=DARK, lw=2, zorder=1)
            col = GREEN if s["check_gain_own_vs_other_child"][1] > 0 else TEXT2
            ax.text(x, y - 0.1, f"{kept_label}\n{ci(s['check_gain_own_vs_other_child'])}", ha="center", va="center",
                    fontsize=12.5, color=col, zorder=5, bbox=dict(fc="white", ec="none", pad=1.5))
    for i, n in enumerate(sorted(leaves)):
        x, y = pos[n]
        fc, tc = yta_colour(leaf_yta[i])
        box(ax, x, y, f"{by[n]['people'] if n in by else ''}\nYTA {leaf_yta[i]:.0%}", fc=fc, tc=tc)
        s = by.get(n)
        if s and not s["accepted"]:  # attempted, rejected split
            ax.plot([x - 0.035, x], [y - 0.13, y - 0.045], color=GRAY, lw=1.5, ls="--")
            ax.plot([x + 0.035, x], [y - 0.13, y - 0.045], color=GRAY, lw=1.5, ls="--")
            ax.text(x, y - 0.19, f"tried, rejected\n{ci(s['check_gain_own_vs_other_child'])}", ha="center", va="center",
                    fontsize=11.5, color=TEXT2)
    for n, (x, y) in pos.items():
        if n in by and by[n]["accepted"]:
            box(ax, x, y, f"{by[n]['people']:,}\npeople" if n == 0 else f"{by[n]['people']:,}")


real = json.load(open(V1 / "tree.splits.json"))
rand = json.load(open(FU / "tree_random4.splits.json"))
real_yta = json.load(open(V1 / "jury.json"))["voices"]["leaf_real_YTA_rate"]
rand_yta = json.load(open(FU / "jury_random4.json"))["voices"]["leaf_real_YTA_rate"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(19, 7.2), gridspec_kw={"width_ratios": [1.45, 1]})
P = {0: (0.5, 0.88), 1: (0.27, 0.6), 2: (0.73, 0.6), 3: (0.12, 0.32), 4: (0.375, 0.32), 5: (0.625, 0.32), 6: (0.88, 0.32)}
draw_tree(a1, real["splits"], real_yta, P, "Real people: splits kept only if they pass", "kept")
by_r = {s["node"]: s for s in rand["splits"]}


def draw_random(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Control: random halves (always split)", fontsize=20, loc="left", color=DARK, pad=10)
    p = {0: (0.5, 0.88), 1: (0.27, 0.6), 2: (0.73, 0.6)}
    leafx = [0.1, 0.36, 0.64, 0.9]
    for n, (x, y) in p.items():
        kids = [p[1], p[2]] if n == 0 else [(leafx[2 * (n - 1)], 0.32), (leafx[2 * (n - 1) + 1], 0.32)]
        for kx, ky in kids:
            ax.plot([x, kx], [y - 0.045, ky + 0.045], color=GRAY, lw=2, zorder=1)
        ax.text(x, y - 0.1, f"forced\n{ci(by_r[n]['check_gain_own_vs_other_child'])}", ha="center", va="center",
                fontsize=12.5, color=TEXT2, zorder=5, bbox=dict(fc="white", ec="none", pad=1.5))
        box(ax, x, y, f"{by_r[n]['people']:,}\npeople" if n == 0 else f"{by_r[n]['people']:,}", w=0.2)
    for x, r in zip(leafx, rand_yta):
        fc, tc = yta_colour(r)
        box(ax, x, 0.32, f"500\nYTA {r:.0%}", w=0.17, fc=fc, tc=tc)


draw_random(a2)
fig.text(0.01, 0.03, "Numbers under each split: how much better each group's own voice predicts its people's held-out comments than "
         "the other group's voice\n(nats per comment, 95% CI over people). Leaf shade: the leaf's people's real rate of saying YTA (darker = harsher).",
         fontsize=13, color=TEXT2, ha="left")
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(HERE / "fig_tree.svg"); fig.savefig(HERE / "fig_tree.png", dpi=80); plt.close(fig)
print("wrote fig_tree")


# ---------- how one split is made (SCHEMATIC panels 1-3; panel 4 REAL root-split gains) ----------
rng = np.random.default_rng(3)
A = rng.normal([-0.9, 0.3], [0.75, 0.9], (70, 2)); B = rng.normal([0.9, -0.2], [0.75, 0.9], (70, 2))
X = np.vstack([A, B]); truth = np.r_[np.zeros(70), np.ones(70)]
seed = (X[:, 0] + 0.35 * X[:, 1] > np.median(X[:, 0] + 0.35 * X[:, 1])).astype(int)
final = truth.astype(int)
fig, ax = plt.subplots(2, 2, figsize=(16, 8.6)); ax = ax.ravel()
cols = np.array([BLUE, ORANGE])
heads = ["1. One voice for everyone", "2. Seed: split on how each person pulls on the voice", "3. Train two voices; people move to the one that\nfits them better (3 rounds)",
         "4. Test on held-out comments"]
for i, a in enumerate(ax[:3]):
    a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
    a.set_xlim(-3.2, 3.2); a.set_ylim(-3, 3)
    a.set_title(heads[i], fontsize=17, loc="left", color=DARK)
ax[0].scatter(X[:, 0], X[:, 1], s=46, color=GRAY, ec="white", lw=0.8)
ax[1].scatter(X[:, 0], X[:, 1], s=46, color=cols[seed], ec="white", lw=0.8)
xx = np.linspace(-3, 3, 2); m = np.median(X[:, 0] + 0.35 * X[:, 1])
ax[1].plot(xx, (m - xx) / 0.35, color=TEXT2, ls="--", lw=1.5)
moved = seed != final
ax[2].scatter(X[~moved, 0], X[~moved, 1], s=46, color=cols[final[~moved]], ec="white", lw=0.8)
ax[2].scatter(X[moved, 0], X[moved, 1], s=70, color=cols[final[moved]], ec=DARK, lw=1.6, zorder=3)
ax[2].text(-3.1, -2.85, "ringed: switched sides", fontsize=13, color=TEXT2)
b = ax[3]
g_real = real["splits"][0]["check_gain_own_vs_other_child"]; g_rand = rand["splits"][0]["check_gain_own_vs_other_child"]
for y, (g, lab, c) in enumerate([(g_rand, "random halves", GRAY), (g_real, "real split", GREEN)]):
    b.barh(y, g[0], color=c, height=0.5); b.plot([g[1], g[2]], [y, y], color=DARK, lw=2)
b.axvline(0, color=TEXT2, lw=1); b.set_yticks([0, 1]); b.set_yticklabels(["random\nhalves", "real\nsplit"], fontsize=15)
b.set_xlim(-0.02, 0.1); b.set_xlabel("own voice minus other voice\n(nats per comment)", fontsize=14)
b.tick_params(axis="x", labelsize=12); b.set_title(heads[3], fontsize=17, loc="left", color=DARK)
b.text(0.097, 1, "keep", color=GREEN, fontsize=16, weight="bold", va="center", ha="right")
b.text(0.097, 0, "≈ 0", color=TEXT2, fontsize=16, weight="bold", va="center", ha="right")
fig.text(0.01, 0.02, "Panels 1-3 are a schematic (dot positions illustrative). Panel 4 is real: the first split of each tree, 95% CI over people.\n"
         "Repeat on each new group until a split fails the test.", fontsize=13, color=TEXT2, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(HERE / "fig_split_steps.svg"); fig.savefig(HERE / "fig_split_steps.png", dpi=80); plt.close(fig)
print("wrote fig_split_steps")
