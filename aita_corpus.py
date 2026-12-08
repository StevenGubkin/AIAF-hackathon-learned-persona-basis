"""Build the r/AmItheAsshole corpora for the author-persona experiment (PLAN.md, to be written). Three subcommands:

  dump            per-PERSON corpus from the Reddit dump (has comment authors): people.jsonl, posts.jsonl, stats.json
  kaggle-download fetch the Kaggle SQLite (jianloongliew/reddit; ~3 GB zip, 8.1 GB unzipped) with the Kaggle API
                  (needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY; `pip install kaggle`)
  kaggle-posts    per-POST evaluation target from the Kaggle SQLite: post text + the real verdict distribution.
                  The Kaggle data has NO comment authors (checked 2026-12-08), so it cannot cluster people; it keeps Reddit
                  comment ids, so authors could be recovered later through Reddit's API.

dump: reads the per-subreddit Reddit dump files (`AmItheAsshole_comments.zst`, `AmItheAsshole_submissions.zst`; newline-delimited
JSON, zstd with a 2 GB window) as a stream; nothing is decompressed to disk. Plain `.jsonl` also works (tests).

Privacy: this is real people's text. The output folder holds it and must never be committed (the repo is public): it is
git-ignored (`data/`). Usernames are replaced by salted hashes; the salt stays in the output folder. `stats.json` holds
aggregate counts only and is the one file meant to be shared through git.

Three streaming passes (about an hour each on a laptop for the full dump):
  1. comments: per person, count top-level verdict comments and words in the date range;
  2. comments again: keep the top-level comments of people who pass --min_verdicts and --min_words;
  3. submissions: title and text of every post those comments answer.
Pass 1 also tallies, per post, the verdicts of ALL commenters (one per top-level verdict comment): the real distribution of human
judgment that the jury of personas is compared with.
Splits: people -> train / held-out people (by hash); posts -> train / route / check / eval (by hash; route assigns people to
voices, check accepts or rejects a split), the same for everyone, so a
person's eval comments answer posts no training comment answered.

    python aita_corpus.py dump --comments AmItheAsshole_comments.zst --submissions AmItheAsshole_submissions.zst --out data/aita
    python aita_corpus.py dump --comments 'data/aita_dump/AmItheAsshole_comments_*.parquet' \
        --submissions data/aita_dump/AmItheAsshole_submissions.parquet --out data/aita     # Kaggle parquet copy of the dump
    python aita_corpus.py kaggle-download --dest data/kaggle_aita
    python aita_corpus.py kaggle-posts --sqlite data/kaggle_aita/AmItheAsshole.sqlite --out data/aita
Both write posts with the same salted post split when given the same --out (one salt file per folder).
"""
import argparse, collections, datetime, hashlib, io, json, os, re, secrets, sqlite3, sys, time
from pathlib import Path

LABELS = ["NTA", "YTA", "ESH", "NAH", "INFO"]
VERDICT = re.compile(r"^\W*(YTA|NTA|ESH|NAH|INFO|YWBTA|YWNBTA)\b", re.I | re.A)   # ASCII only: "İNFO" must not match
CANON = {"YWBTA": "YTA", "YWNBTA": "NTA"}
BOTS = {"AutoModerator", "Judgement_Bot_AITA", "AITAMod", "[deleted]", "u/[deleted]", ""}
MAX_VERDICTS_PER_YEAR = 365 * 60   # >60 verdicts a day on average: a bot. Real heavy users reach ~26/day; the known bots (AutoModerator,
                                   # welcome bot) never open with a verdict, so they are already excluded as non-top-level
GONE = {"[deleted]", "[removed]", ""}
USER_MENTION = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{3,20}")


POST_ID = re.compile(r"/comments/([a-z0-9]+)(?:/[^/]*/([a-z0-9]+))?")


def parquet_records(paths):
    """Yield dump-format dicts from the Kaggle parquet re-upload of the dump (bwandowando/reddit-ramitheasshole-subreddit-2013-to-2024).
    Its comments have author (already a pseudonymous id), created ('YYYY-MM-DD HH:MM', UTC), link, body, but NO parent id: a comment
    that opens with a verdict is treated as top-level (nearly all are), every other comment as a reply, so only verdict comments
    are used from this source. Submissions: author, title, created, link, text."""
    import pyarrow.parquet as pq
    for path in paths:
        f = pq.ParquetFile(path); cols = set(f.schema_arrow.names)
        want = [c for c in ("author", "created", "link", "body", "title", "text") if c in cols]
        for batch in f.iter_batches(batch_size=100_000, columns=want):
            for r in batch.to_pylist():
                m = POST_ID.search(r.get("link") or "")
                if not m:
                    continue
                t = int(datetime.datetime.strptime(r["created"], "%Y-%m-%d %H:%M").replace(tzinfo=datetime.timezone.utc).timestamp())
                if "body" in r:
                    body = r["body"] or ""
                    yield {"author": r["author"], "body": body, "created_utc": t, "link_id": "t3_" + m.group(1), "id": m.group(2),
                           "parent_id": "t3_" + m.group(1) if VERDICT.match(body) else "t1_unknown"}
                else:
                    yield {"id": m.group(1), "author": r["author"], "title": r.get("title"), "selftext": r.get("text"), "created_utc": t}


def records(path):
    """Yield dicts from a .zst or .jsonl dump, or from parquet files (a glob, e.g. 'data/aita_dump/*comments_*.parquet'), streaming."""
    if "*" in str(path) or str(path).endswith(".parquet"):
        import glob
        paths = sorted(glob.glob(str(path)))
        assert paths, f"no files match {path}"
        yield from parquet_records(paths)
        return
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


SPLITS = ["train", "route", "check", "eval"]


def splitter(spec, salt):
    """post id -> split name, by salted hash; spec = percents for train,route,check,eval."""
    cuts = list(__import__("itertools").accumulate(int(x) for x in spec.split(",")))
    assert len(cuts) == len(SPLITS) and cuts[-1] == 100, "--post_split needs 4 percents summing to 100"
    return lambda post: SPLITS[next(i for i, c in enumerate(cuts) if bucket("post:" + post, salt) < c)]


def progress(i, t0, what):
    if i % 2_000_000 == 0 and i:
        print(f"  {what}: {i/1e6:.0f}M records, {time.time()-t0:.0f}s", flush=True)


def salt_for(out):
    out.mkdir(parents=True, exist_ok=True); f = out / "SALT_DO_NOT_SHARE"
    if not f.exists():
        f.write_text(secrets.token_hex(16))
    return f.read_text().strip()


KAGGLE_DATASET = "jianloongliew/reddit"


def cmd_kaggle_download(args):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("pip install kaggle (and put your API token in ~/.kaggle/kaggle.json)")
    api = KaggleApi(); api.authenticate()
    dest = Path(args.dest); dest.mkdir(parents=True, exist_ok=True)
    print(f"downloading {KAGGLE_DATASET} to {dest} (about 3 GB, unzipped to 8.1 GB) ...", flush=True)
    api.dataset_download_files(KAGGLE_DATASET, path=str(dest), unzip=True, quiet=False)
    print("files:", sorted(p.name for p in dest.iterdir()))


def cmd_kaggle_posts(args):
    """posts.jsonl from the Kaggle SQLite: title, text, created time, split, and two verdict distributions:
    `verdicts_top_level` (our regex over top-level comments, as in `dump`) and `verdicts_breakdown` (the dataset's own counts)."""
    out = Path(args.out); salt = salt_for(out)
    con = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    rowid_to_post = dict(con.execute("select id, submission_id from submission"))
    tally = collections.defaultdict(lambda: [0] * len(LABELS)); t0 = time.time(); n = 0
    for i, (sub, msg) in enumerate(con.execute("select submission_id, message from comment where parent_id like 't3_%'")):
        progress(i, t0, "top-level comments")
        m = VERDICT.match(msg or "")
        if m:
            post = rowid_to_post.get(sub, sub) if isinstance(sub, int) else sub
            tally[post][LABELS.index(CANON.get(m.group(1).upper(), m.group(1).upper()))] += 1; n += 1
    post_split = splitter(args.post_split, salt); totals = []
    with open(out / "posts.jsonl", "w") as f:
        q = ("select s.submission_id, s.title, s.selftext, s.created_utc, b.nta, b.yta, b.esh, b.nah, b.info "
             "from submission s left join breakdown b on b.id = s.id")
        for post, title, text, created, *bd in con.execute(q):
            text = USER_MENTION.sub("u/[user]", (text or "").strip())
            if text in GONE or "open forum" in (title or "").lower():
                continue
            top = dict(zip(LABELS, tally.get(post, [0] * len(LABELS)))); totals.append(sum(top.values()))
            f.write(json.dumps({"post": post, "title": title, "text": text, "created_utc": int(created),
                                "split": post_split(post),
                                "verdicts_top_level": top,
                                "verdicts_breakdown": dict(zip(LABELS, bd)) if bd[0] is not None else None}) + "\n")
    totals.sort(); qt = lambda p: totals[min(len(totals) - 1, int(p * len(totals)))] if totals else None
    stats = {"source": f"kaggle:{KAGGLE_DATASET}", "posts_written": len(totals), "top_level_verdict_comments": n,
             "top_level_verdicts_per_post_quartiles": [qt(p) for p in (.25, .5, .75)],
             "posts_with_>=20_verdicts": sum(t >= 20 for t in totals), "posts_with_>=100_verdicts": sum(t >= 100 for t in totals)}
    (out / "stats_kaggle_posts.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats, indent=1))


def cmd_dump(args):
    out = Path(args.out); salt = salt_for(out)
    lo, hi = (int(datetime.datetime.fromisoformat(d).replace(tzinfo=datetime.timezone.utc).timestamp()) for d in (args.start, args.end))
    post_split = splitter(args.post_split, salt)

    # pass 1: activity per person
    nv, nw = collections.Counter(), collections.Counter(); t0 = time.time(); n_top = 0
    tally = {}   # post -> verdict counts over ALL commenters (the human distribution the jury is compared with)
    for i, r in enumerate(records(args.comments)):
        progress(i, t0, "pass 1"); c = top_level_comment(r, lo, hi)
        if c:
            n_top += 1; nw[c[0]] += len(c[2].split()); m = VERDICT.match(c[2]); nv[c[0]] += bool(m)
            if m:
                tally.setdefault(c[1], [0] * len(LABELS))[LABELS.index(CANON.get(m.group(1).upper(), m.group(1).upper()))] += 1
    years = max((hi - lo) / (365.25 * 86400), 1 / 12)
    bots = {a for a in nv if nv[a] > MAX_VERDICTS_PER_YEAR * years}
    keep = {a for a in nv if nv[a] >= args.min_verdicts and nw[a] >= args.min_words} - bots
    print(f"dropped {len(bots)} likely bots (> {MAX_VERDICTS_PER_YEAR}/year verdicts)", flush=True)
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
            f.write(json.dumps({"post": p, "split": post_split(p), **posts[p],
                                "verdicts_all_commenters": dict(zip(LABELS, tally.get(p, [0] * len(LABELS))))}) + "\n")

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
             "posts_with_>=20_kept_people": sum(1 for v in per_post.values() if v >= 20),
             "all_commenter_verdicts_per_used_post_quartiles": [q(sorted(sum(tally.get(p, [0])) for p in used), x) for x in (.25, .5, .75)]}}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump", help="per-person corpus from the Reddit dump")
    p.add_argument("--comments", required=True); p.add_argument("--submissions", required=True)
    p.add_argument("--out", default="data/aita")
    p.add_argument("--start", default="2019-01-01"); p.add_argument("--end", default="2025-01-01")
    p.add_argument("--min_verdicts", type=int, default=50); p.add_argument("--min_words", type=int, default=3000)
    p.add_argument("--heldout_people", type=int, default=20, help="percent of people held out entirely")
    p.add_argument("--post_split", default="60,10,10,20", help="percent of posts: train,route,check,eval")
    p = sub.add_parser("kaggle-download", help="fetch the Kaggle AITA SQLite with the Kaggle API")
    p.add_argument("--dest", default="data/kaggle_aita")
    p = sub.add_parser("kaggle-posts", help="per-post evaluation target from the Kaggle SQLite")
    p.add_argument("--sqlite", default="data/kaggle_aita/AmItheAsshole.sqlite"); p.add_argument("--out", default="data/aita")
    p.add_argument("--post_split", default="60,10,10,20", help="percent of posts: train,route,check,eval")
    args = ap.parse_args()
    {"dump": cmd_dump, "kaggle-download": cmd_kaggle_download, "kaggle-posts": cmd_kaggle_posts}[args.cmd](args)


if __name__ == "__main__":
    main()
