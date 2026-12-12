"""Choose 200 members stratified by independence (party-unity defection rate), split 100 trained / 100 held-out.

Eligible: enough clean text (>= min_words), >= 200 party-unity votes (so delegates drop out), never switched party
in 1995-2024 (Voteview party codes; independents counted with the Democrats they caucus with).
Bins: the 50 most independent, then 50 sampled at random from each third of the rest (upper-middle, lower-middle,
most loyal). Split balanced on bin x caucus x chamber.

usage: python select_members.py --census census --voteview voteview/members.csv
writes census/split_train.txt, census/split_heldout.txt, census/selection.csv
"""
import argparse, csv, random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", default="census")
    ap.add_argument("--voteview", default="voteview/members.csv")
    ap.add_argument("--min_words", type=int, default=330_000)
    ap.add_argument("--per_bin", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    parties = defaultdict(set)
    for r in csv.DictReader(open(a.voteview, encoding="utf-8")):
        if r["chamber"] in ("House", "Senate") and 104 <= int(r["congress"]) <= 118 and r["bioguide_id"]:
            pc = int(float(r["party_code"]))
            parties[r["bioguide_id"]].add("R" if pc == 200 else "D" if pc in (100, 328) else "O")
    switchers = {b for b, s in parties.items() if len(s) > 1}

    rows = list(csv.DictReader(open(f"{a.census}/defection.csv")))
    elig, why = [], defaultdict(int)
    for r in rows:
        if int(r["clean_words"]) < a.min_words:
            why["too little text"] += 1; continue
        if not r["defect"] or int(r["unity_votes"]) < 200:
            why["< 200 unity votes (incl. delegates)"] += 1; continue
        if r["bioguide"] in switchers:
            why["party switcher"] += 1; continue
        caucus = {"Democrat": "D", "Republican": "R", "Independent": "D"}.get(r["party"])
        if caucus is None:
            why["other party"] += 1; continue
        r = dict(r, defect=float(r["defect"]), caucus=caucus)
        elig.append(r)
    print(f"eligible {len(elig)}; excluded among those with enough text: "
          f"{ {k: v for k, v in why.items() if k != 'too little text'} }")

    elig.sort(key=lambda r: -r["defect"])
    top, rest = elig[:a.per_bin], elig[a.per_bin:]
    third = len(rest) // 3
    bands = [rest[:third], rest[third:2 * third], rest[2 * third:]]
    chosen = [dict(r, bin=0) for r in top]
    for b, band in enumerate(bands, start=1):
        chosen += [dict(r, bin=b) for r in rng.sample(band, a.per_bin)]

    groups = defaultdict(list)
    for r in chosen:
        groups[(r["bin"], r["caucus"], r["chamber"])].append(r)
    train, held, idx = [], [], 0
    for k in sorted(groups):
        g = groups[k]; rng.shuffle(g)
        for r in g:
            (train if idx % 2 == 0 else held).append(r); idx += 1
    for name, s in [("train", train), ("heldout", held)]:
        open(f"{a.census}/split_{name}.txt", "w").write("\n".join(r["bioguide"] for r in s) + "\n")
    with open(f"{a.census}/selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bioguide", "name", "caucus", "chamber", "defect", "bin", "split", "clean_words"])
        w.writeheader()
        for name, s in [("train", train), ("heldout", held)]:
            for r in s:
                w.writerow({k: r[k] for k in ["bioguide", "name", "caucus", "chamber", "defect", "bin", "clean_words"]} | {"split": name})
    for b in range(4):
        lo = min(r["defect"] for r in chosen if r["bin"] == b); hi = max(r["defect"] for r in chosen if r["bin"] == b)
        print(f"bin {b}: defection {lo:.3f}-{hi:.3f}  train {sum(r['bin']==b for r in train)}  held {sum(r['bin']==b for r in held)}")
    for name, s in [("train", train), ("heldout", held)]:
        c = defaultdict(int)
        for r in s:
            c[(r["caucus"], r["chamber"])] += 1
        print(f"{name}: {len(s)}  {dict(c)}")
    print("most independent trained:", ", ".join(f"{r['name']} {r['defect']:.2f}" for r in train if r["bin"] == 0)[:400])


if __name__ == "__main__":
    main()
