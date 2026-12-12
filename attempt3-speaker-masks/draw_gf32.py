"""Picture of GF(32) line codes vs random blocks on the real 32 x 32 block grid (3 speakers, 3 lines each)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from gf32_masks import Q, block_mask, route

COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
OVER, GRID, TXT, TXT2 = "#2b2b2b", "#e2e2e2", "#1f1f1f", "#6b6b6b"

# A and B share slope 5 (disjoint intercepts); C has slope 9 (meets A and B 9 times each)
codes = {"A": (5, (0, 11, 22)), "B": (5, (3, 14, 27)), "C": (9, (7, 19, 30))}
lines = {k: block_mask(c) for k, c in codes.items()}
rng = np.random.default_rng(3)
rand = {}
for k in "ABC":
    m = np.zeros(Q * Q, bool); m[rng.choice(Q * Q, 3 * Q, replace=False)] = True
    rand[k] = m.reshape(Q, Q)


def shared(ms):
    return {f"{a}&{b}": int((ms[a] & ms[b]).sum()) for a, b in [("A", "B"), ("A", "C"), ("B", "C")]}


def draw(ax, ms, title=None):
    ax.set_xlim(0, Q); ax.set_ylim(Q, 0); ax.set_aspect("equal"); ax.axis("off")
    for i in range(Q):
        for j in range(Q):
            own = [k for k, m in ms.items() if m[i, j]]
            fc = "white" if not own else (COL[own[0]] if len(own) == 1 else OVER)
            if own:
                ax.add_patch(Rectangle((j + 0.05, i + 0.05), 0.9, 0.9, fc=fc, ec="none"))
    ax.add_patch(Rectangle((0, 0), Q, Q, fc="none", ec="#8a8a8a", lw=1))
    for t in range(0, Q + 1, 8):
        ax.plot([t, t], [0, Q], color=GRID, lw=0.6, zorder=0); ax.plot([0, Q], [t, t], color=GRID, lw=0.6, zorder=0)
    if title:
        ax.set_title(title, fontsize=11, color=TXT, pad=6)


def colload(ax, m, color):
    ax.bar(np.arange(Q), m.sum(0), width=0.8, color=color)
    ax.set_xlim(-0.5, Q - 0.5); ax.set_ylim(0, 8)
    ax.set_yticks([0, 3, 6]); ax.tick_params(labelsize=7, colors=TXT2, length=2)
    ax.set_xticks([]); ax.axhline(3, color=TXT2, lw=0.6, ls=":")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


fig = plt.figure(figsize=(15, 9.6))
gs = fig.add_gridspec(4, 5, height_ratios=[1, 0.16, 1, 0.16], width_ratios=[1, 1, 1, 1, 1.25],
                      hspace=0.12, wspace=0.12, left=0.03, right=0.99, top=0.88, bottom=0.04)
fig.suptitle("GF(32) line codes vs random blocks, on the real 32 x 32 block grid", fontsize=15, color=TXT,
             x=0.03, ha="left", y=0.975)
fig.text(0.03, 0.935, "Each square = one block of a weight matrix (rows: input block α, columns: output block β; "
         "for a 1024 x 3072 matrix a block is 32 x 96 weights).  Each speaker owns 96 of 1,024 blocks (9.4%).\n"
         "Bars under each grid: how many blocks the speaker owns in each output column (dotted line = 3). "
         "Even bars = balanced routing.", fontsize=9.5, color=TXT2, va="top")

rows = [("GF(32) lines", lines,
         "Each speaker: 3 parallel lines\nβ = s·α + c  in GF(32).\n\n"
         "A: s = 5,  c = 0, 11, 22\nB: s = 5,  c = 3, 14, 27\nC: s = 9,  c = 7, 19, 30\n\n"
         "Shared blocks: {sh}.\nSame slope (A, B): never meet.\nDifferent slope: exactly 3 x 3 = 9.\n"
         "Every column: exactly 3 blocks."),
        ("Random blocks", rand,
         "Each speaker: 96 random blocks.\n\n\n\n\n\n"
         "Shared blocks: {sh}.\nAcross 100 speakers: 0 to 22 per pair.\n\n"
         "Columns: 0 to 10 blocks (uneven load).")]
for r, (name, ms, desc) in enumerate(rows):
    for c, k in enumerate("ABC"):
        ax = fig.add_subplot(gs[2 * r, c]); draw(ax, {k: ms[k]}, f"Speaker {k}" if r == 0 else None)
        colload(fig.add_subplot(gs[2 * r + 1, c]), ms[k], COL[k])
    ax = fig.add_subplot(gs[2 * r, 3]); draw(ax, ms, "All three (dark = shared)" if r == 0 else None)
    tx = fig.add_subplot(gs[2 * r:2 * r + 2, 4]); tx.axis("off")
    sh = ", ".join(f"{a} {b}" for a, b in shared(ms).items())
    tx.text(0.02, 0.97, name, fontsize=13, fontweight="bold", color=TXT, va="top")
    tx.text(0.02, 0.84, desc.format(sh=sh), fontsize=10, color=TXT, va="top", linespacing=1.4)

for ext in ("png", "svg"):
    fig.savefig(f"gf32_codes.{ext}", dpi=120)

# sanity: routing table for speaker A's first line, first 8 output blocks
print("A line c=0: alpha for beta=0..7:", route(codes["A"])[0][:8])
print(shared(lines), shared(rand))
