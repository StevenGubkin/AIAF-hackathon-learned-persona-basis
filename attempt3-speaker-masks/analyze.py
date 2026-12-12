"""Summarise runs/<mode>/results.json: speaker specificity, attribution, held-out false alarms, party, overlap.

usage: python analyze.py runs/lines runs/blocks runs/lora [--out runs/summary.json]
All CIs: 95% bootstrap over speakers (2000 resamples).
"""
import argparse, json
import numpy as np

B = 2000


def boot(x, rng):
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ranks(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def spearman_ci(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(np.corrcoef(ranks(x), ranks(y))[0, 1])
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        bs.append(np.corrcoef(ranks(x[i]), ranks(y[i]))[0, 1])
    return rho, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def overlap_matrix(r):
    """Shared blocks between trained speakers' codes (lines: from codes; blocks: rebuilt from the seed)."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from masks import build_codes
    m, _ = build_codes(r["args"]["mode"], len(r["train_spk"]), r["args"]["seed"])
    m = m.numpy().reshape(len(m), -1)
    return m @ m.T


def summarise(path, rng):
    r = json.load(open(f"{path}/results.json"))
    L = np.array(r["L"]); n = len(r["train_spk"]); spk = r["eval_spk"]; meta = r["meta"]
    T, base = L[:n], L[n]
    own = np.array([T[i, i] for i in range(n)])
    other = (T[:, :n].sum(0) - own) / (n - 1)
    out = dict(mode=r["args"]["mode"], lr=r["args"]["lr"], per_speaker_params_M=r["per_speaker_params"] / 1e6,
               train_min=r["train_time"] / 60)
    out["base_loss_trained"] = float(base[:n].mean())
    out["own_loss"] = float(own.mean())
    out["gain_own_vs_base"] = boot(base[:n] - own, rng)            # does a speaker's own code fit their new speeches?
    out["gap_other_minus_own"] = boot(other - own, rng)           # is it specific to them?
    out["attribution_acc"] = float(np.mean(T[:, :n].argmin(0) == np.arange(n)))
    out["attribution_top5"] = float(np.mean([i in np.argsort(T[:, i])[:5] for i in range(n)]))
    # held-out speakers: best code's gain over base, vs trained speakers' own gain
    h = np.arange(n, len(spk))
    best_h = base[h] - T[:, h].min(0)
    mean_h = base[h] - T[:, h].mean(0)
    out["heldout_best_code_gain"] = boot(best_h, rng)
    out["heldout_mean_code_gain"] = boot(mean_h, rng)
    out["trained_mean_other_code_gain"] = boot(base[:n] - other, rng)
    # margin of best code over the average code: trained (own) vs held-out (any) -> AUROC of "is this a known speaker"
    marg_t = other - own
    marg_h = T[:, h].mean(0) - T[:, h].min(0)
    out["known_speaker_auroc"] = float(np.mean(marg_t[:, None] > marg_h[None, :]) +
                                       0.5 * np.mean(marg_t[:, None] == marg_h[None, :]))
    # ---- party, independence, state -------------------------------------------------------------
    cau = [meta[x].get("caucus") or {"Democrat": "D", "Republican": "R"}.get(meta[x]["party"], "D") for x in spk]
    dfc = np.array([meta[x].get("defect", np.nan) for x in spk], float)
    bins = np.array([meta[x].get("bin", -1) for x in spk])
    st = [meta[x].get("state") for x in spk]
    pe, bp = np.full(len(spk), np.nan), np.full(len(spk), np.nan)
    se = np.full(len(spk), np.nan)
    for j in range(len(spk)):
        same = [k for k in range(n) if k != j and cau[k] == cau[j]]
        opp = [k for k in range(n) if k != j and cau[k] != cau[j]]
        pe[j] = T[opp, j].mean() - T[same, j].mean()          # party effect: other-party codes fit worse by this much
        if j < n:
            bp[j] = T[same, j].mean() - T[j, j]                 # beyond-party specificity: own vs same-party codes
        ss = [k for k in range(n) if k != j and st[j] is not None and st[k] == st[j]]
        so = [k for k in range(n) if k != j and st[j] is not None and st[k] != st[j]]
        if ss:
            se[j] = T[so, j].mean() - T[ss, j].mean()           # state effect: other-state codes fit worse by this much
    out["party_effect_trained"] = boot(pe[:n], rng)
    out["party_effect_heldout"] = boot(pe[n:], rng)
    out["state_effect_all"] = boot(se[~np.isnan(se)], rng) if np.any(~np.isnan(se)) else None
    out["beyond_party_specificity"] = boot(bp[:n], rng)
    for nm, v, idx in [("party_effect", pe, np.arange(len(spk))), ("beyond_party", bp, np.arange(n))]:
        ok = idx[~np.isnan(v[idx]) & ~np.isnan(dfc[idx])]
        out[f"{nm}_spearman_vs_defection"] = spearman_ci(dfc[ok], v[ok], rng)
        out[f"{nm}_by_independence_bin"] = {int(b): boot(v[ok][bins[ok] == b], rng) for b in range(4) if np.sum(bins[ok] == b) > 2}
        b0, b3 = ok[bins[ok] == 0], ok[bins[ok] == 3]
        if len(b0) > 2 and len(b3) > 2:
            d = [v[rng.choice(b0, len(b0))].mean() - v[rng.choice(b3, len(b3))].mean() for _ in range(B)]
            out[f"{nm}_most_independent_minus_most_loyal"] = (float(v[b0].mean() - v[b3].mean()),
                                                               float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    # same-state senators control: own code vs the other same-state trained senator's code
    sen = [j for j in range(n) if meta[spk[j]]["chamber"] == "Senate"]
    pairs = [(j, k) for j in sen for k in sen if k != j and st[k] == st[j]]
    if pairs:
        out["own_vs_same_state_senator"] = boot([T[k, j] - T[j, j] for j, k in pairs], rng)
        out["n_same_state_senator_pairs"] = len(pairs)
    # crosstalk: does sharing blocks with speaker j make code k fit j's text better?
    if out["mode"] != "lora":
        O = overlap_matrix(r)
        ks, js = np.where(~np.eye(n, dtype=bool))
        g = base[js] - T[ks, js]  # gain of code k on trained speaker j
        ov = O[ks, js]
        out["overlap_values"] = sorted(set(int(v) for v in np.unique(ov)))
        out["crosstalk_corr_overlap_gain"] = float(np.corrcoef(ov, g)[0, 1]) if ov.std() > 0 else None
        if out["mode"] == "lines":
            out["cross_gain_same_slope(0 shared)"] = float(g[ov == 0].mean())
            out["cross_gain_diff_slope(9 shared)"] = float(g[ov == 9].mean())
    return out, own, other, base[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/summary.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res, per = {}, {}
    for p in a.runs:
        s, own, other, base = summarise(p, rng)
        res[s["mode"]] = s; per[s["mode"]] = (own, other, base)
        print(f"\n== {p}")
        for k, v in s.items():
            print(f"  {k}: {v}")
    # paired comparisons (same trained speakers, same eval text)
    modes = list(per)
    res["paired"] = {}
    for i in range(len(modes)):
        for j in range(i + 1, len(modes)):
            a_, b_ = modes[i], modes[j]
            ga = per[a_][1] - per[a_][0]; gb = per[b_][1] - per[b_][0]
            oa = per[a_][2] - per[a_][0]; ob = per[b_][2] - per[b_][0]
            res["paired"][f"{a_}_minus_{b_}"] = dict(gap=boot(ga - gb, rng), gain=boot(oa - ob, rng))
            print(f"  paired {a_} - {b_}: gap {res['paired'][f'{a_}_minus_{b_}']['gap']}, "
                  f"gain {res['paired'][f'{a_}_minus_{b_}']['gain']}")
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
