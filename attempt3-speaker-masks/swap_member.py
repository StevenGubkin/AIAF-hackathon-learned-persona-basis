"""Swap one held-out member into training and one trained member out, within the same stratum, patching
census/split_*.txt, census/selection.csv and data/tokens.pt in place (same text rules as prep.py).

Used once: Bernard Sanders (S000033, held-out) <-> Frank Lautenberg (L000123, trained); both are in the most-loyal
band, Democratic caucus, Senate (defection 3.1% vs 3.2%). Done so the author could vibe-check a voice he knows.

usage: python swap_member.py --into S000033 --out_of L000123 --conspeak <files_dir>
"""
import argparse, csv, json, os
import torch
from transformers import AutoTokenizer
from prep import clean, keep, chunks

ap = argparse.ArgumentParser()
ap.add_argument("--into", required=True)
ap.add_argument("--out_of", required=True)
ap.add_argument("--conspeak", required=True)
ap.add_argument("--census", default="census")
ap.add_argument("--data", default="data/tokens.pt")
ap.add_argument("--train_tokens", type=int, default=400_000)
ap.add_argument("--val_tokens", type=int, default=4_096)
a = ap.parse_args()

sel = list(csv.DictReader(open(f"{a.census}/selection.csv")))
row = {r["bioguide"]: r for r in sel}
A, B = row[a.into], row[a.out_of]
assert A["split"] == "heldout" and B["split"] == "train"
assert (A["bin"], A["caucus"], A["chamber"]) == (B["bin"], B["caucus"], B["chamber"]), "must be the same stratum"
A["split"], B["split"] = "train", "heldout"
with open(f"{a.census}/selection.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
for s in ("train", "heldout"):
    open(f"{a.census}/split_{s}.txt", "w").write("\n".join(r["bioguide"] for r in sel if r["split"] == s) + "\n")

d = torch.load(a.data)
tok = AutoTokenizer.from_pretrained(d["model"])
seq = d["seq"]
j = json.load(open(os.path.join(a.conspeak, a.into + ".json")))
sp = sorted((x for x in j["speeches"] if keep(clean(x.get("text", "")))), key=lambda x: x.get("date") or "")
texts = [clean(x["text"]) for x in sp]
ev, used = chunks(tok, texts, d["eval"][a.into].numel(), seq, from_end=True)
assert torch.equal(ev, d["eval"][a.into]), "eval text must be unchanged"
nv = a.val_tokens // seq
tr, _ = chunks(tok, texts[:min(used)], a.train_tokens + nv * seq, seq, from_end=True)
d["train"][a.into], d["val"][a.into] = tr[:-nv], tr[-nv:]
del d["train"][a.out_of], d["val"][a.out_of]
d["meta"][a.into]["split"], d["meta"][a.out_of]["split"] = "train", "heldout"
torch.save(d, a.data)
print(f"{A['name']} -> train ({tuple(tr[:-nv].shape)} train chunks), {B['name']} -> held-out; "
      f"train speakers {len(d['train'])}")
