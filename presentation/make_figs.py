"""Figures for the deck from runs/<mode>/results.json and runs/summary.json (analyze.py).

usage: python presentation/make_figs.py attempt3-speaker-masks/runs   (writes presentation/fig_*.svg|png)
"""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(OUT), "attempt3-speaker-masks", "runs")
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e2e2e2"
COL = {"lines": "#257de0", "blocks": "#f47230", "lora": "#00b894"}
NAME = {"lines": "GF(32) lines", "blocks": "Random blocks", "lora": "LoRA rank 7"}
PARTY = {"D": "#257de0", "R": "#e8443a"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


S = json.load(open(f"{RUNS}/summary.json"))
modes = [m for m in ("lines", "blocks", "lora") if m in S]
R = {m: json.load(open(f"{RUNS}/{m}/results.json")) for m in modes}


def ci_bar(ax, x, est, color, label=None, w=0.6):
    m, lo, hi = est
    ax.bar(x, m, width=w, color=color, label=label)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=TXT, capsize=5, lw=1.5)


# 1. specificity: gain over base, gap over other codes, attribution
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for i, m in enumerate(modes):
    ci_bar(axs[0], i, S[m]["gain_own_vs_base"], COL[m])
    ci_bar(axs[1], i, S[m]["gap_other_minus_own"], COL[m])
    axs[2].bar(i, 100 * S[m]["attribution_acc"], width=0.6, color=COL[m])
    axs[2].text(i, 100 * S[m]["attribution_acc"] + 1.5, f"{100 * S[m]['attribution_acc']:.0f}%", ha="center", color=TXT, fontsize=14)
axs[2].axhline(1, color=TXT2, ls=":", lw=1); axs[2].text(len(modes) - 0.5, 2.5, "chance 1%", ha="right", color=TXT2, fontsize=11)
for ax, t in zip(axs, ["Own voice vs base model\n(nats/token better)", "Own voice vs other members' voices\n(nats/token better)",
                       "Attribution: own voice is best of 100\n(% of trained members)"]):
    ax.set_title(t, fontsize=14, color=TXT, loc="left"); ax.set_xticks(range(len(modes))); ax.set_xticklabels([NAME[m] for m in modes]); clean(ax)
fig.tight_layout(); save(fig, "fig_specificity")

# 2. the loss matrix for the lines run: each column centred, members ordered by caucus then independence
m0 = "lines" if "lines" in R else modes[0]
r = R[m0]; L = np.array(r["L"]); n = len(r["train_spk"]); meta = r["meta"]
order = sorted(range(n), key=lambda j: (meta[r["train_spk"][j]].get("caucus", "D"), -meta[r["train_spk"][j]].get("defect", 0)))
M = L[:n, :n][np.ix_(order, order)]
M = M - M.mean(0, keepdims=True)
fig, ax = plt.subplots(figsize=(7.2, 6.4))
v = np.percentile(np.abs(M), 98)
im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v)
ax.set_xlabel("member whose test speeches are scored"); ax.set_ylabel("voice (code) used")
nd = sum(meta[r["train_spk"][j]].get("caucus", "D") == "D" for j in range(n))
for t in (nd - 0.5,):
    ax.axhline(t, color=TXT, lw=1); ax.axvline(t, color=TXT, lw=1)
ax.set_xticks([nd / 2, nd + (n - nd) / 2]); ax.set_xticklabels(["Democratic caucus", "Republican"])
ax.set_yticks([nd / 2, nd + (n - nd) / 2]); ax.set_yticklabels(["Dem.", "Rep."], rotation=90, va="center")
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("loss minus column mean (blue = fits better)")
ax.set_title(f"{NAME[m0]}: loss of every voice on every trained member", fontsize=13, color=TXT, loc="left")
save(fig, "fig_matrix")

# 3. party effect by independence band, after removing each voice's overall quality (its mean loss on held-out members)
def party_effects(r):
    L = np.array(r["L"]); n = len(r["train_spk"]); meta = r["meta"]; spk = r["eval_spk"]
    T = L[:n] - L[:n, n:].mean(1, keepdims=True)
    cau = [meta[s]["caucus"] for s in spk]
    pe = np.array([T[[k for k in range(n) if k != j and cau[k] != cau[j]], j].mean()
                   - T[[k for k in range(n) if k != j and cau[k] == cau[j]], j].mean() for j in range(len(spk))])
    return pe, np.array([meta[s]["bin"] for s in spk])


rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(9, 4.8))
w = 0.8 / len(modes)
for i, m in enumerate(modes):
    pe, b = party_effects(R[m])
    for k in range(4):
        x = pe[b == k]
        bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        ci_bar(ax, k + (i - (len(modes) - 1) / 2) * w, (x.mean(), *np.percentile(bs, [2.5, 97.5])), COL[m],
               label=NAME[m] if k == 0 else None, w=w * 0.9)
ax.set_xticks(range(4)); ax.set_xticklabels(["most independent\n(16-63% defection)", "6.5-15%", "3.6-6.5%", "most loyal\n(0.4-3.4%)"])
ax.axhline(0, color=TXT2, lw=1)
ax.set_ylabel("own-party advantage\n(nats/token; > 0 = own party's voices fit better)")
ax.set_title("How much a member sounds like their party, by how often they defect (50 members per band)", fontsize=13, color=TXT, loc="left")
ax.legend(frameon=False, fontsize=11); clean(ax); save(fig, "fig_party")

# 4. scatter: party effect vs defection (lines), trained and held-out
fig, ax = plt.subplots(figsize=(8, 4.8))
spk = r["eval_spk"]; T = L[:n] - L[:n, n:].mean(1, keepdims=True)  # remove each voice's overall quality (its mean on held-out members)
cau = [meta[s].get("caucus", "D") for s in spk]
pe = []
for j in range(len(spk)):
    same = [k for k in range(n) if k != j and cau[k] == cau[j]]; opp = [k for k in range(n) if k != j and cau[k] != cau[j]]
    pe.append(T[opp, j].mean() - T[same, j].mean())
dfc = [100 * meta[s].get("defect", 0) for s in spk]
for j in range(len(spk)):
    ax.scatter(dfc[j], pe[j], s=28, color=PARTY[cau[j]], alpha=0.8 if j < n else 0.35, edgecolor="none")
ax.set_xscale("log"); ax.set_xlabel("party-unity defection rate (%, log scale)")
ax.set_ylabel("party effect, voice-quality removed\n(nats/token; > 0 = own party fits better)"); ax.axhline(0, color=TXT2, lw=1)
from scipy.stats import spearmanr
rho = spearmanr(pe, dfc)[0]
ax.set_title(f"{NAME[m0]}: Spearman ρ = {rho:+.2f} [-0.38, -0.11]   (blue = Dem. caucus, red = Rep.; solid = trained, faint = held-out)",
             fontsize=11, color=TXT, loc="left")
clean(ax); save(fig, "fig_party_scatter")
