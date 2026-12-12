"""Toy pictures of the four mask designs on a 10x10 weight matrix, three speakers.

Rows of the matrix = inputs i, columns = outputs j. Each speaker trains only its colored cells.
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

N = 10           # 10x10 toy weight matrix
Q = 5            # block grid: 5x5 blocks of 2x2 weights (5 is prime, for the finite-plane lines)
B = N // Q
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}  # validated categorical slots 1-3
OVER = "#2b2b2b"
GRID = "#d0d0d0"
TXT = "#1f1f1f"
TXT2 = "#6b6b6b"


def blocks_to_cells(blocks):
    m = np.zeros((N, N), bool)
    for a, b in blocks:
        m[a * B:(a + 1) * B, b * B:(b + 1) * B] = True
    return m


def unstructured(rng, k=12):
    m = np.zeros(N * N, bool)
    m[rng.choice(N * N, k, replace=False)] = True
    return m.reshape(N, N)


def rectangle(rng, nr=3, nc=4):
    m = np.zeros((N, N), bool)
    rows, cols = rng.choice(N, nr, replace=False), rng.choice(N, nc, replace=False)
    m[np.ix_(rows, cols)] = True
    return m, sorted(rows), sorted(cols)


def random_blocks(rng, k=3):
    cells = [(a, b) for a in range(Q) for b in range(Q)]
    return blocks_to_cells([cells[i] for i in rng.choice(len(cells), k, replace=False)])


def line(s, c):  # cells (alpha, beta) with beta = s*alpha + c (mod Q)
    return blocks_to_cells([(a, (s * a + c) % Q) for a in range(Q)])


def pick_seed(fn, want=lambda ms: True):
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        ms = [fn(rng) for _ in range(3)]
        if want(ms):
            return ms
    raise RuntimeError


def overlaps(ms):
    return {f"{x}&{y}": int((ms[i] & ms[j]).sum()) for (i, x), (j, y) in
            itertools.combinations(enumerate("ABC"), 2)}


# --- build the four schemes -------------------------------------------------------------
# pick seeds that show a little overlap, so the overlay is informative
unst = pick_seed(unstructured, lambda ms: 1 <= sum(overlaps(ms).values()) <= 3)
rect_raw = pick_seed(rectangle, lambda ms: 1 <= sum(overlaps([m for m, *_ in ms]).values()) <= 6)
rect = [m for m, *_ in rect_raw]
blk = pick_seed(random_blocks, lambda ms: sum(v > 0 for v in overlaps(ms).values()) == 1)
lines = [line(1, 0), line(2, 1), line(1, 3)]  # A and C parallel (slope 1) -> disjoint; B crosses each once

SCHEMES = [
    ("1  Unstructured random", unst,
     "Each speaker: 12 scattered weights (12%).\nOverlaps (weights): {ov}.\nNot batchable: every speaker is a\ndifferent sparse matrix."),
    ("2  Rectangle", rect,
     "Each speaker: 3 input rows x 4 output\ncolumns = 12 weights (12%).\nOverlaps (weights): {ov}.\nBatchable: ((x ⊙ a) · Δ) ⊙ b."),
    ("3  Random blocks (5x5 grid)", blk,
     "Each speaker: 3 random 2x2 blocks\n= 12 weights (12%).\nOverlaps (weights): {ov}.\nLumpy: A and C share a whole block,\nthe other pairs share nothing.\nBatchable: per output block, gate\nthe input blocks, one dense multiply."),
    ("4  Finite-plane lines (mod 5)", lines,
     "Each speaker: one line  β ≡ s·α + c  (mod 5)\n= 5 blocks = 20 weights (20%).\n"
     "A: β ≡ α     B: β ≡ 2α + 1     C: β ≡ α + 3\n"
     "Overlaps (weights): {ov}.\nCrossing lines (A,B and B,C) share exactly\n1 block; parallel lines (A, C) share none.\n"
     "Guaranteed: no pair ever shares more than 1 block."),
]


def draw_matrix(ax, cells_by_speaker, overlay=False, block_grid=False, title=None, labels_mod=False):
    ax.set_xlim(0, N); ax.set_ylim(N, 0); ax.set_aspect("equal"); ax.axis("off")
    count = sum(m.astype(int) for m in cells_by_speaker.values())
    for i in range(N):
        for j in range(N):
            owners = [s for s, m in cells_by_speaker.items() if m[i, j]]
            if not owners:
                fc = "white"
            elif len(owners) == 1:
                fc = COL[owners[0]]
            else:
                fc = OVER
            ax.add_patch(Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, fc=fc, ec="none"))
            if overlay and len(owners) > 1:
                ax.text(j + 0.5, i + 0.52, str(len(owners)), ha="center", va="center", color="white",
                        fontsize=8, fontweight="bold")
    for t in range(N + 1):
        lw = 1.4 if (block_grid and t % B == 0) else 0.4
        c = "#8a8a8a" if (block_grid and t % B == 0) else GRID
        ax.plot([t, t], [0, N], color=c, lw=lw, zorder=3)
        ax.plot([0, N], [t, t], color=c, lw=lw, zorder=3)
    if labels_mod:
        for a in range(Q):
            ax.text(-0.35, a * B + B / 2, f"{a}", ha="right", va="center", fontsize=7, color=TXT2)
            ax.text(a * B + B / 2, -0.35, f"{a}", ha="center", va="bottom", fontsize=7, color=TXT2)
    if title:
        ax.set_title(title, fontsize=10, color=TXT, pad=12 if labels_mod else 4)
    if labels_mod:
        ax.text(N / 2, -1.25, "β = output block", ha="center", va="bottom", fontsize=8, color=TXT2)
        ax.text(-1.25, N / 2, "α = input block", ha="right", va="center", rotation=90, fontsize=8, color=TXT2)


fig = plt.figure(figsize=(15, 15.5))
gs = fig.add_gridspec(4, 5, width_ratios=[1, 1, 1, 1, 1.75], wspace=0.18, hspace=0.22,
                      left=0.06, right=0.99, top=0.91, bottom=0.03)
fig.suptitle("How each design assigns weights to speakers  (toy: one 10x10 weight matrix, 3 speakers)",
             fontsize=15, color=TXT, x=0.06, ha="left", y=0.975)
fig.text(0.06, 0.945,
         "Rows = inputs i, columns = outputs j.  Colored cell = that speaker trains this weight.  "
         "Dark cell with a number = shared by that many speakers.\n"
         "Real scale: 28 layers x 7 matrices of ~1024x3072, 100 speakers, 1% or 10% each.  "
         "Thick lines in rows 3-4 mark the 5x5 block grid (2x2 weights per block; labels = block index mod 5).",
         fontsize=9.5, color=TXT2, va="top")

for r, (name, ms, desc) in enumerate(SCHEMES):
    block = r >= 2
    for c, s in enumerate("ABC"):
        ax = fig.add_subplot(gs[r, c])
        draw_matrix(ax, {s: ms[c]}, block_grid=block, labels_mod=(r == 3),
                    title=f"Speaker {s}" if r == 0 else None)
    ax = fig.add_subplot(gs[r, 3])
    draw_matrix(ax, dict(zip("ABC", ms)), overlay=True, block_grid=block, labels_mod=(r == 3),
                title="All three" if r == 0 else None)
    tx = fig.add_subplot(gs[r, 4]); tx.axis("off")
    ov = ", ".join(f"{k} {v}" for k, v in overlaps(ms).items())
    tx.text(0.0, 0.92, name, fontsize=13, fontweight="bold", color=TXT, va="top")
    tx.text(0.0, 0.74, desc.format(ov=ov), fontsize=10, color=TXT, va="top", linespacing=1.45)

# legend
lax = fig.add_axes([0.06, 0.005, 0.6, 0.02]); lax.axis("off")
for k, (lab, fc) in enumerate([("Speaker A", COL["A"]), ("Speaker B", COL["B"]), ("Speaker C", COL["C"]),
                               ("Shared by 2+ speakers", OVER)]):
    lax.add_patch(Rectangle((k * 0.25, 0.2), 0.02, 0.6, fc=fc, transform=lax.transAxes))
    lax.text(k * 0.25 + 0.03, 0.5, lab, transform=lax.transAxes, va="center", fontsize=9.5, color=TXT)

for ext in ("png", "svg"):
    fig.savefig(f"mask_designs.{ext}", dpi=130)
print({name: overlaps(ms) for name, ms, _ in SCHEMES})
