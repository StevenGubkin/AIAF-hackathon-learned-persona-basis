"""Turn ConSpeak (one JSON per member of Congress) into token tensors for the speaker-mask experiment.

For every chosen member: drop procedural speeches, sort by date, hold out the LATEST speeches as eval text
(eval_tokens), and for trained members take up to train_tokens of the speeches just before that as training text.
Each speech ends with the EOS token; the stream is cut into seq-token chunks.

usage: python prep.py --conspeak <files_dir> --census <census_dir> --out data
"""
import argparse, csv, json, os, re
import torch
from transformers import AutoTokenizer

MIN_WORDS = 50
PROC = re.compile(
    r"\b(i yield (back|the balance|myself|such time|\d+ minutes?)|reserve the balance of my time|"
    r"ask(s)? unanimous consent|absence of a quorum|quorum call|move to suspend the rules|"
    r"the yeas and nays|i move to reconsider|motion to reconsider|without objection, it is so ordered|"
    r"i demand a recorded vote|request for a recorded vote)\b", re.I)


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def keep(t):
    w = t.split()
    return len(w) >= MIN_WORDS and not (len(w) < 150 and PROC.search(t))


def chunks(tok, texts, budget, seq, from_end):
    """Tokenize speeches (newest first if from_end) until `budget` tokens; return (n, seq) int32 and used indices."""
    order = range(len(texts) - 1, -1, -1) if from_end else range(len(texts))
    ids, used, n = [], [], 0
    for i in order:
        t = tok(texts[i], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids.append(t); used.append(i); n += len(t)
        if n >= budget:
            break
    if from_end:  # restore chronological order
        ids, used = ids[::-1], used[::-1]
    flat = [x for t in ids for x in t]
    k = min(len(flat), budget) // seq
    return torch.tensor(flat[:k * seq], dtype=torch.int32).view(k, seq), set(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conspeak", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--train_tokens", type=int, default=400_000)
    ap.add_argument("--eval_tokens", type=int, default=8_192)
    ap.add_argument("--val_tokens", type=int, default=4_096, help="end of the training period, for choosing LRs")
    ap.add_argument("--seq", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    meta_rows = {r["bioguide"]: r for r in csv.DictReader(open(os.path.join(a.census, "members.csv")))}
    sel = {r["bioguide"]: r for r in csv.DictReader(open(os.path.join(a.census, "selection.csv")))}
    split = {s: open(os.path.join(a.census, f"split_{s}.txt")).read().split() for s in ("train", "heldout")}

    out = {"seq": a.seq, "model": a.model, "train": {}, "val": {}, "eval": {}, "meta": {}}
    for s in ("train", "heldout"):
        for b in split[s]:
            d = json.load(open(os.path.join(a.conspeak, b + ".json")))
            sp = sorted((x for x in d["speeches"] if keep(clean(x.get("text", "")))), key=lambda x: x.get("date") or "")
            texts = [clean(x["text"]) for x in sp]
            ev, used = chunks(tok, texts, a.eval_tokens, a.seq, from_end=True)
            out["eval"][b] = ev
            first_eval = min(used)
            if s == "train":
                nv = a.val_tokens // a.seq
                tr, _ = chunks(tok, texts[:first_eval], a.train_tokens + nv * a.seq, a.seq, from_end=True)
                out["train"][b], out["val"][b] = tr[:-nv], tr[-nv:]  # val = the latest part of the training period
            m, z = meta_rows[b], sel[b]
            terms = d.get("terms") or [{}]
            out["meta"][b] = dict(split=s, name=m["name"], party=m["party"], caucus=z["caucus"], chamber=m["chamber"],
                                  icpsr=m["icpsr"], state=terms[-1].get("state"), defect=float(z["defect"]), bin=int(z["bin"]),
                                  eval_from=sp[first_eval].get("date"), eval_to=sp[-1].get("date"))
            print(f"{s:8s} {b} {m['name'][:24]:24s} {m['party'][:3]} {m['chamber'][:3]} "
                  f"eval {tuple(ev.shape)} from {out['meta'][b]['eval_from']}"
                  + (f"  train {tuple(out['train'][b].shape)}" if s == "train" else ""), flush=True)
    torch.save(out, os.path.join(a.out, "tokens.pt"))
    ntr = sum(v.numel() for v in out["train"].values()); nev = sum(v.numel() for v in out["eval"].values())
    print(f"saved {a.out}/tokens.pt: train {ntr/1e6:.1f}M tokens over {len(out['train'])} speakers, "
          f"eval {nev/1e6:.2f}M tokens over {len(out['eval'])} speakers")


if __name__ == "__main__":
    main()
