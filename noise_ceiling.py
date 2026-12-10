"""Noise ceiling for predicting how contested an r/AmItheAsshole post is (CPU, about a minute).

Splits each eval post's commenters into two random halves and asks how well one half's verdict distribution predicts the other's:
the best any model can hope to do with this many verdicts per post. Reads the corpus built by `aita_corpus.py dump`.

    python noise_ceiling.py data/aita/posts.jsonl

Prints split-half Spearman of verdict entropy H, its Spearman-Brown full-sample reliability and the implied ceiling on
rho(predicted H, real H) (~0.93 on the 2023-24 corpus), half-vs-half AUROC for contested posts (no verdict above 70%), half-vs-half
JSD, and the corpus-prior and uniform JSDs (the bars a model has to beat).
"""
import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

LABELS = ["NTA", "YTA", "ESH", "NAH", "INFO"]


def entropy(P):
    P = np.clip(P, 1e-12, 1)
    return -(P * np.log(P)).sum(1)


def jsd(P, Q):
    M = (P + Q) / 2
    return entropy(M) - (entropy(P) + entropy(Q)) / 2


def main(path, min_verdicts=20, reps=5, seed=0):
    C = []
    for line in open(path):
        p = json.loads(line)
        if p["split"] != "eval":
            continue
        c = np.array([p["verdicts_all_commenters"][lab] for lab in LABELS])
        if c.sum() >= min_verdicts:
            C.append(c)
    C = np.array(C)
    rng = np.random.default_rng(seed)
    print(f"eval posts with >= {min_verdicts} verdicts: {len(C)}; median verdicts per post {np.median(C.sum(1)):.0f}")

    def halves(c):
        v = np.repeat(np.arange(5), c)
        rng.shuffle(v)
        h = len(v) // 2
        return np.bincount(v[:h], minlength=5), np.bincount(v[h:2 * h], minlength=5)

    R = []
    for _ in range(reps):
        A, B = zip(*[halves(c) for c in C])
        pa = np.array(A, float); pa /= pa.sum(1, keepdims=True)
        pb = np.array(B, float); pb /= pb.sum(1, keepdims=True)
        r = spearmanr(entropy(pa), entropy(pb))[0]
        cb = pb.max(1) < 0.7                      # contested in half B
        rk = rankdata(entropy(pa))
        auroc = (rk[cb].sum() - cb.sum() * (cb.sum() + 1) / 2) / (cb.sum() * (~cb).sum())
        R.append((r, auroc, jsd(pa, pb).mean()))
    r, auroc, half_jsd = np.array(R).mean(0)
    sb = 2 * r / (1 + r)
    P = C / C.sum(1, keepdims=True)
    prior = P.mean(0)
    print(f"split-half Spearman of H {r:.3f}; Spearman-Brown reliability {sb:.3f}; ceiling on rho(pred H, real H) ~ {np.sqrt(sb):.3f}")
    print(f"half-vs-half AUROC for contested posts {auroc:.3f}; half-vs-half JSD {half_jsd:.4f}")
    print(f"contested share {np.mean(P.max(1) < 0.7):.3f}; corpus prior " + ", ".join(f"{l} {x:.3f}" for l, x in zip(LABELS, prior)))
    print(f"JSD to real: corpus prior {jsd(np.tile(prior, (len(P), 1)), P).mean():.4f}, uniform {jsd(np.full_like(P, 0.2), P).mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
