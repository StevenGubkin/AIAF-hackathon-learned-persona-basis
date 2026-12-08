"""Build the per-person r/AmItheAsshole corpus for the author-persona experiment (PLAN.md, to be written).

Reads the per-subreddit Reddit dump files (`AmItheAsshole_comments.zst`, `AmItheAsshole_submissions.zst`; newline-delimited
JSON, zstd with a 2 GB window) as a stream; nothing is decompressed to disk. Plain `.jsonl` also works (tests).

Privacy: this is real people's text. The output folder holds it and must never be committed (the repo is public): it is
git-ignored (`data/`). Usernames are replaced by salted hashes; the salt stays in the output folder. `stats.json` holds
aggregate counts only and is the one file meant to be shared through git.

Three streaming passes (about an hour each on a laptop for the full dump):
  1. comments: per person, count top-level verdict comments and words in the date range;
  2. comments again: keep the top-level comments of people who pass --min_verdicts and --min_words;
  3. submissions: title and text of every post those comments answer.
Splits: people -> train / held-out people (by hash); posts -> train / assign / eval (by hash), the same for everyone, so a
person's eval comments answer posts no training comment answered.

    python aita_corpus.py --comments AmItheAsshole_comments.zst --submissions AmItheAsshole_submissions.zst --out data/aita
"""
import argparse, collections, datetime, hashlib, io, json, os, re, secrets, sys, time
from pathlib import Path

VERDICT = re.compile(r"^\W*(YTA|NTA|ESH|NAH|INFO|YWBTA|YWNBTA)\b", re.I)
CANON = {"YWBTA": "YTA", "YWNBTA": "NTA"}
BOTS = {"AutoModerator", "Judgement_Bot_AITA", "AITAMod", "[deleted]", ""}
GONE = {"[deleted]", "[removed]", ""}
USER_MENTION = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{3,20}")


def records(path):
    """Yield dicts from a .zst or .jsonl dump, streaming."""
    if str(path).endswith(".zst"):
        import zstandard
        with open(path, "rb") as fh:
            reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(fh)
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
                if line.strip():
                    yield json.loads(line)
    else:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def ts(r):
    return int(float(r.get("created_utc") or 0))


def top_level_comment(r, lo, hi):
    """(author, post_id, body) for a usable top-level comment in [lo, hi), else None."""
    a, body = r.get("author") or "", (r.get("body") or "").strip()
    if a in BOTS or a.lower().endswith("bot") or body in GONE or not lo <= ts(r) < hi:
        return None
    if not str(r.get("parent_id", "")).startswith("t3_"):
        return None
    return a, r["link_id"].split("_", 1)[-1], body


def bucket(key, salt, n=100):
    return int(hashlib.sha256((salt + "|" + key).encode()).hexdigest()[:8], 16) % n


def progress(i, t0, what):
    if i % 2_000_000 == 0 and i:
        print(f"  {what}: {i/1e6:.0f}M records, {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comments", required=True); ap.add_argument("--submissions", required=True)
    ap.add_argument("--out", default="data/aita")
    ap.add_argument("--start", default="2019-01-01"); ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--min_verdicts", type=int, default=50); ap.add_argument("--min_words", type=int, default=3000)
    ap.add_argument("--heldout_people", type=int, default=20, help="percent of people held out entirely")
    ap.add_argument("--post_split", default="60,20,20", help="percent of posts: train,assign,eval")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    salt_file = out / "SALT_DO_NOT_SHARE"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    salt = salt_file.read_text().strip()
    lo, hi = (int(datetime.datetime.fromisoformat(d).replace(tzinfo=datetime.timezone.utc).timestamp()) for d in (args.start, args.end))
    tr, asg, _ = (int(x) for x in args.post_split.split(","))

    # pass 1: activity per person
    nv, nw = collections.Counter(), collections.Counter(); t0 = time.time(); n_top = 0
    for i, r in enumerate(records(args.comments)):
        progress(i, t0, "pass 1"); c = top_level_comment(r, lo, hi)
        if c:
            n_top += 1; nw[c[0]] += len(c[2].split()); nv[c[0]] += bool(VERDICT.match(c[2]))
    keep = {a for a in nv if nv[a] >= args.min_verdicts and nw[a] >= args.min_words}
    print(f"pass 1: {n_top} top-level comments by {len(nw)} people; {len(keep)} pass >= {args.min_verdicts} verdicts and "
          f">= {args.min_words} words", flush=True)

    # pass 2: their comments
    people = {a: [] for a in keep}; t0 = time.time()
    for i, r in enumerate(records(args.comments)):
        progress(i, t0, "pass 2"); c = top_level_comment(r, lo, hi)
        if c and c[0] in people:
            m = VERDICT.match(c[2])
            people[c[0]].append({"post": c[1], "t": ts(r), "verdict": CANON.get(m.group(1).upper(), m.group(1).upper()) if m else None,
                                 "text": USER_MENTION.sub("u/[user]", c[2])})
    posts_needed = {c["post"] for cs in people.values() for c in cs}

    # pass 3: the posts they answered
    posts = {}; t0 = time.time()
    for i, r in enumerate(records(args.submissions)):
        progress(i, t0, "pass 3")
        if r.get("id") in posts_needed:
            posts[r["id"]] = {"title": r.get("title") or "", "text": USER_MENTION.sub("u/[user]", (r.get("selftext") or "").strip())}

    def post_split(p):
        b = bucket("post:" + p, salt)
        return "train" if b < tr else "assign" if b < tr + asg else "eval"

    n_written = collections.Counter()
    with open(out / "people.jsonl", "w") as f:
        for a in sorted(people, key=lambda a: hashlib.sha256((salt + a).encode()).hexdigest()):
            cs = sorted((c for c in people[a] if c["post"] in posts and posts[c["post"]]["text"] not in GONE), key=lambda c: c["t"])
            for c in cs:
                c["split"] = post_split(c["post"])
            pid = hashlib.sha256((salt + "|user:" + a).encode()).hexdigest()[:16]
            role = "heldout" if bucket("user:" + a, salt) < args.heldout_people else "train"
            f.write(json.dumps({"person": pid, "role": role, "comments": cs}) + "\n"); n_written[role] += 1
    used = {c["post"] for cs in people.values() for c in cs}
    with open(out / "posts.jsonl", "w") as f:
        for p in sorted(used & set(posts)):
            f.write(json.dumps({"post": p, "split": post_split(p), **posts[p]}) + "\n")

    # aggregate statistics only (safe to share)
    thr = {f">={v} verdicts & >={w} words": sum(1 for a in nv if nv[a] >= v and nw[a] >= w)
           for v in (10, 20, 50, 100, 200) for w in (1000, 3000, 10000)}
    per_post = collections.Counter(c["post"] for cs in people.values() for c in cs)
    words = sorted(nw[a] for a in keep); verd = sorted(nv[a] for a in keep)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
    stats = {"date_range": [args.start, args.end], "top_level_comments": n_top, "people_with_a_top_level_comment": len(nw),
             "people_passing_threshold": thr, "kept": {"min_verdicts": args.min_verdicts, "min_words": args.min_words, "people": len(keep),
             "train_people": n_written["train"], "heldout_people": n_written["heldout"],
             "verdicts_quartiles": [q(verd, p) for p in (.25, .5, .75)], "words_quartiles": [q(words, p) for p in (.25, .5, .75)],
             "posts_answered": len(used), "posts_found": len(used & set(posts)),
             "kept_people_per_post_quartiles": [q(sorted(per_post.values()), p) for p in (.25, .5, .75, .9, .99)],
             "posts_with_>=5_kept_people": sum(1 for v in per_post.values() if v >= 5),
             "posts_with_>=20_kept_people": sum(1 for v in per_post.values() if v >= 20)}}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
