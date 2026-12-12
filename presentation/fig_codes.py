"""Two-panel picture of GF(32) line codes for the deck: same slope (never meet) vs different slope (meet in exactly 9 blocks)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "attempt3-speaker-masks"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from gf32_masks import block_mask
OUT = os.path.dirname(os.path.abspath(__file__))
A, B, C = (5, [0, 11, 22]), (5, [3, 14, 27]), (9, [7, 19, 30])
plt.rcParams.update({"font.family": "Helvetica Neue"})
cm = ListedColormap(["#ffffff", "#257de0", "#e8443a", "#191919"])
fig, axs = plt.subplots(1, 2, figsize=(12, 6.2))
for ax, (X, Y, t) in zip(axs, [(A, B, "Same slope"), (A, C, "Different slopes")]):
    a, b = block_mask(X).astype(int), block_mask(Y).astype(int)
    M = a + 2 * b
    ax.imshow(M, cmap=cm, vmin=0, vmax=3)
    ax.set_xticks(np.arange(-.5, 32, 1), minor=True); ax.set_yticks(np.arange(-.5, 32, 1), minor=True)
    ax.grid(which="minor", color="#eeeeee", lw=0.5); ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values(): s.set_color("#bbbbbb")
    ax.set_title(f"{t}: {(a & b).sum()} shared blocks", fontsize=20, color="#191919", pad=12)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(f"{OUT}/fig_codes.{ext}", dpi=150, bbox_inches="tight")
print("wrote fig_codes")
