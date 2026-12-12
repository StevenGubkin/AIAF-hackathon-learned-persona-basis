"""Census of ConSpeak (one JSON per member): clean words per member after dropping procedural speech.

usage: python -I conspeak_census.py <files_dir> <out_dir>
"""
import csv, json, os, random, re, sys
from collections import Counter

FILES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
MEMBER = re.compile(r"^[A-Z]\d{6}\.json$")
MIN_WORDS = 50  # shorter speeches are almost all procedural
PROC = re.compile(
    r"\b(i yield (back|the balance|myself|such time|\d+ minutes?)|reserve the balance of my time|"
    r"ask(s)? unanimous consent|absence of a quorum|quorum call|move to suspend the rules|"
    r"the yeas and nays|i move to reconsider|motion to reconsider|without objection, it is so ordered|"
    r"i demand a recorded vote|request for a recorded vote)\b", re.I)
INSERT = re.compile(r"\[(from the|from|by)\b", re.I)  # articles inserted into the Record


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def keep(t):
    w = t.split()
    if len(w) < MIN_WORDS:
        return False
    # long speeches that merely contain a procedural phrase are kept; short-ish ones dominated by it are dropped
    if len(w) < 150 and PROC.search(t):
        return False
    return True


rows, skipped, totals = [], Counter(), Counter()
for fn in sorted(os.listdir(FILES)):
    if not fn.endswith(".json"):
        continue
    if not MEMBER.match(fn):
        skipped[fn] += 1
        continue
    try:
        d = json.load(open(os.path.join(FILES, fn)))
    except Exception as e:
        skipped["bad:" + fn] += 1
        continue
    sp = d.get("speeches", [])
    raw = kept = n_kept = ins = 0
    years, by_year = Counter(), Counter()
    for s in sp:
        t = clean(s.get("text", ""))
        nw = len(t.split())
        raw += nw
        if not keep(t):
            continue
        if INSERT.search(t[:400]):
            ins += 1
        kept += nw
        n_kept += 1
        y = (s.get("date") or "0000")[:4]
        by_year[y] += nw
    terms = d.get("terms", [])
    last = terms[-1] if terms else {}
    parties = Counter(s.get("party") for s in sp if s.get("party"))
    chambers = Counter(s.get("chamber") for s in sp if s.get("chamber"))
    yrs = sorted(by_year)
    rows.append(dict(
        bioguide=d.get("bioguide", fn[:-5]), icpsr=(d.get("id") or {}).get("icpsr"),
        name=" ".join(x for x in [(d.get("name") or {}).get("first"), (d.get("name") or {}).get("last")] if x),
        party=parties.most_common(1)[0][0] if parties else last.get("party"),
        chamber=chambers.most_common(1)[0][0] if chambers else last.get("type"),
        n_speeches=len(sp), n_kept=n_kept, raw_words=raw, clean_words=kept,
        first_year=yrs[0] if yrs else "", last_year=yrs[-1] if yrs else "",
        last_year_words=by_year[yrs[-1]] if yrs else 0, insert_like=ins))
    totals["raw"] += raw; totals["clean"] += kept

rows.sort(key=lambda r: -r["clean_words"])
with open(os.path.join(OUT, "members.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

TOK = 1.3  # rough tokens per word
print(f"members {len(rows)}; skipped non-member files {sum(v for k, v in skipped.items() if not k.startswith('bad:'))}: "
      f"{[k for k in skipped if not k.startswith('bad:')][:8]}; unreadable {[k for k in skipped if k.startswith('bad:')]}")
print(f"words raw {totals['raw']/1e6:.0f}M, after procedural filter {totals['clean']/1e6:.0f}M "
      f"({totals['clean']/max(totals['raw'],1):.0%})")
for th in [0.5e6, 1e6, 2e6, 4e6]:
    print(f"members with >= {th*TOK/1e6:.1f}M tokens (~{th/1e6:.1f}M clean words): {sum(r['clean_words']>=th for r in rows)}")
top = rows[:200]
print("rank 100 / 200 clean words (M):", *[round(rows[i]["clean_words"]/1e6, 2) for i in (99, 199) if i < len(rows)])
print("top-200 party x chamber:", Counter((r["party"], r["chamber"]) for r in top).most_common())
print("top-200 last year:", Counter(r["last_year"] for r in top).most_common(8))
print("top-200 share of speeches that look like inserted articles:",
      f"{sum(r['insert_like'] for r in top)/max(sum(r['n_kept'] for r in top),1):.1%}")

# stratified random split of the top 200 into trained / held-out, balanced on party x chamber
rng = random.Random(0)
groups = {}
for r in top:
    groups.setdefault((r["party"], r["chamber"]), []).append(r)
train, held, idx = [], [], 0
for k in sorted(groups, key=str):
    g = groups[k][:]; rng.shuffle(g)
    for r in g:  # alternate within each stratum, carrying the parity across strata
        (train if idx % 2 == 0 else held).append(r); idx += 1
for name, s in [("train", train), ("heldout", held)]:
    with open(os.path.join(OUT, f"split_{name}.txt"), "w") as f:
        f.write("\n".join(r["bioguide"] for r in s) + "\n")
    print(f"{name}: {len(s)} members, {sum(r['clean_words'] for r in s)*TOK/1e6:.0f}M tokens, "
          f"min {min(r['clean_words'] for r in s)*TOK/1e6:.2f}M, "
          f"parties {dict(Counter(r['party'] for r in s))}, chambers {dict(Counter(r['chamber'] for r in s))}")
