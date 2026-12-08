#!/usr/bin/env python3
"""
A tree of soft-prompt "voices" learned from real r/AmItheAsshole commenters (rung 1 of MOONSHOT.md), and the jury test.

Input: the private corpus from `aita_corpus.py dump` (people.jsonl, posts.jsonl). Real people's text: never commit it, and
never publish anything per person. `tree.pt` maps pseudonymous person ids to leaves: keep it private too. `jury.json` holds
aggregates only.

Subcommands:
  tree  : top-down bisecting k-means with soft-prompt centroids on the frozen base model.
          root = one prompt trained on everyone; then, while there are < --max_leaves leaves, split the largest open leaf:
            seed: per-person gradients of the parent prompt (random projection to --proj dims), split at the median of PC1;
            Lloyd rounds: train each child on its people's TRAIN comments; reassign each person to the child that scores
              their ROUTE comments better (each side kept >= --min_frac); stop early when < 2% of people move;
            accept the split if, on CHECK comments, people score better under their own child than under the other
              child (both trained equally, so random groups give ~0) by >= --min_gain with a 95% bootstrap interval
              (over people) above 0; otherwise the leaf is closed. --random_groups is the control (random halves).
  jury  : on EVAL posts (no training comment answered them) with >= --min_verdicts real verdicts:
            the jury's verdict distribution (leaves weighted by share of people) vs the real all-commenter one
            (Jensen-Shannon divergence; all posts and contested ones), against baselines (no prompt, the written
            init prompt, the root = one voice trained on everyone, the jury with equal weights);
            held-out PEOPLE (never used to build the tree): routed by their route comments, scored on their eval
            comments, as the tree grows (coverage curve);
            error correlation between leaves, N_eff, spread of the voices, and whether each leaf's voice inherits its
            people's harshness (real YTA rate vs the voice's mean p(YTA)).
  fake  : a small synthetic corpus for the smoke test (no real data).

Score of one comment under a voice: w * log p(verdict | post) + mean over tokens of log p(reasons | post, verdict).
The verdict is written as its canonical label (" NTA", " YTA", ...); the reasons are the rest of the comment.
Prompt: "<voice>r/AmItheAsshole post\\nTitle: <title>\\n\\n<text>\\n\\nTop-level comment:" + " <LABEL>" + "<rest of comment>".

    python aita_tree.py tree --corpus data/aita --out runs/tree.pt
    python aita_tree.py jury --corpus data/aita --tree runs/tree.pt --out runs/jury.json
"""
import argparse, hashlib, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch

from persona_basis import load, enc, bos_ids, make_batch, hidden_for, token_logp, DEFAULT_BASE, pinned_revision
from aita_corpus import LABELS, VERDICT

INIT_TEXT = ("The following are comments from r/AmItheAsshole. Commenters read a post, give a verdict (NTA, YTA, ESH, NAH "
             "or INFO) and explain their reasoning.\n\n")


WRITTEN_PERSONAS = [   # baseline: kinds of commenter described in words (no training)
    "a harsh commenter who usually finds that the poster is the asshole",
    "a lenient commenter who usually sides with the poster",
    "a contrarian commenter who often disagrees with the majority",
    "a cynical commenter who often thinks everyone involved behaved badly",
    "a cautious commenter who often asks for more information before judging",
    "an empathetic commenter who tries to see every side and rarely blames anyone",
]


def written_softs(tok, model, texts):
    """(N,K,d) token embeddings of written prompts, left-padded with newline tokens to a common length."""
    E = model.get_input_embeddings().weight.detach()
    ids = [enc(tok, t) for t in texts]; K = max(map(len, ids)); pad = enc(tok, "\n")[-1]
    return torch.stack([E[torch.tensor([pad] * (K - len(i)) + i, device=E.device)].float() for i in ids]).cpu()


# --------------------------------------------------------------------------- data
def iter_jsonl(path):
    with open(path) as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def load_corpus(corpus, role, n_people, min_each, seed):
    """People of one role (train / heldout) with >= min_each verdict comments in each of train, route, check, eval.
    people.jsonl is in salted-hash order (random), so the first n_people eligible ones are a random sample."""
    people = []
    for p in iter_jsonl(Path(corpus) / "people.jsonl"):
        if p["role"] != role:
            continue
        by = {s: [c for c in p["comments"] if c["split"] == s and c["verdict"]] for s in ("train", "route", "check", "eval")}
        if all(len(v) >= min_each for v in by.values()):
            people.append({"person": p["person"], **by})
            if len(people) >= n_people:
                break
    return people


def load_posts(corpus, ids=None):
    return {p["post"]: p for p in iter_jsonl(Path(corpus) / "posts.jsonl") if ids is None or p["post"] in ids}


class Coder:
    """Tokenises posts and comments; caches post prompts."""

    def __init__(self, tok, posts, max_post_chars, max_r):
        self.tok, self.posts, self.max_post_chars, self.max_r = tok, posts, max_post_chars, max_r
        self.cache = {}
        self.label_ids = [enc(tok, " " + l) for l in LABELS]

    def prompt(self, post):
        if post not in self.cache:
            p = self.posts[post]; text = (p.get("text") or "")[: self.max_post_chars]
            self.cache[post] = enc(self.tok, f"r/AmItheAsshole post\nTitle: {p.get('title') or ''}\n\n{text}\n\nTop-level comment:")
        return self.cache[post]

    def comment(self, c):
        """(prompt ids, response ids, number of verdict tokens) or None."""
        if c["post"] not in self.posts:
            return None
        m = VERDICT.match(c["text"]); rest = c["text"][m.end():].rstrip() if m else ""
        v = self.label_ids[LABELS.index(c["verdict"])]
        r = enc(self.tok, rest)[: self.max_r] if rest.strip() else []
        return self.prompt(c["post"]), v + r, len(v)


# --------------------------------------------------------------------------- scoring / training
def batches(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i:i + bs]


def comment_terms(model, soft, exs, dev, bos, grad=False, ckpt=False):
    """exs: [(prompt, resp, n_v)] -> (B,N) verdict log p and (B,N) mean reasons log p per token (0 if no reasons)."""
    batch = make_batch([(p, r) for p, r, _ in exs], dev)
    with torch.set_grad_enabled(grad):
        lp = token_logp(model, hidden_for(model, soft, batch, bos), batch.tgt, batch.valid, ckpt=ckpt)   # (B,N,T)
    nv = torch.tensor([n for _, _, n in exs], device=dev)
    T = lp.shape[-1]; pos = torch.arange(T, device=dev)[None, :]
    vmask = (pos < nv[:, None]).float(); rmask = batch.valid * (1 - vmask)
    v = (lp * vmask[:, None, :]).sum(-1)
    r = (lp * rmask[:, None, :]).sum(-1) / rmask.sum(-1).clamp(min=1)[:, None]
    return v, r


def score_people(model, softs, people_exs, dev, bos, bs, w):
    """softs: (N,K,d). people_exs: [[ex,...] per person] -> (P,N) mean score, (P,N) mean verdict lp, (P,N) mean reasons lp."""
    flat = [(i, e) for i, exs in enumerate(people_exs) for e in exs]
    V = torch.zeros(len(flat), softs.shape[0]); R = torch.zeros_like(V)
    for j in range(0, len(flat), bs):
        chunk = flat[j:j + bs]
        v, r = comment_terms(model, softs, [e for _, e in chunk], dev, bos)
        V[j:j + len(chunk)] = v.float().cpu(); R[j:j + len(chunk)] = r.float().cpu()
    who = torch.tensor([i for i, _ in flat]); P = len(people_exs)
    cnt = torch.zeros(P).index_add_(0, who, torch.ones(len(flat))).clamp(min=1)[:, None]
    mv = torch.zeros(P, V.shape[1]).index_add_(0, who, V) / cnt
    mr = torch.zeros(P, V.shape[1]).index_add_(0, who, R) / cnt
    return w * mv + mr, mv, mr


def train_prompt(model, z, exs, args, dev, bos, emb_std, steps, tag):
    """Maximise mean comment score of one prompt (z = soft / emb_std, (K,d) fp32) on exs. Returns the trained z."""
    z = z.clone().to(dev).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=args.lr); rng = random.Random(args.seed + len(exs))
    t0 = time.time(); run = None
    for step in range(1, steps + 1):
        b = rng.sample(exs, min(args.bs, len(exs)))
        v, r = comment_terms(model, (z * emb_std)[None], b, dev, bos, grad=True, ckpt=args.ckpt)
        loss = -(args.w * v + r).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        run = loss.item() if run is None else 0.95 * run + 0.05 * loss.item()
        if step == steps or step % args.log == 0:
            print(f"    [{tag}] step {step}/{steps} loss(ema) {run:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return z.detach()


def person_gradients(model, z, people_exs, args, dev, bos, emb_std):
    """(P, proj) random projections of each person's gradient of -score wrt the prompt."""
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    proj = (torch.randn(z.numel(), args.proj, generator=g) / math.sqrt(args.proj)).to(dev)
    out = []
    for exs in people_exs:
        zz = z.clone().to(dev).requires_grad_(True)
        v, r = comment_terms(model, (zz * emb_std)[None], exs[: args.grad_comments], dev, bos, grad=True, ckpt=args.ckpt)
        (-(args.w * v + r).mean()).backward()
        out.append((zz.grad.reshape(-1).float() @ proj).cpu())
    return torch.stack(out)


def balance(assign, margin, min_frac):
    """Keep each side >= min_frac of people by moving those with the smallest margin."""
    P = len(assign); need = math.ceil(min_frac * P)
    for side in (0, 1):
        short = need - int((assign == side).sum())
        if short > 0:
            cand = [i for i in torch.argsort(margin.abs()).tolist() if assign[i] != side][:short]
            assign[cand] = side
    return assign


def boot_ci(x, reps=2000, seed=0):
    x = np.asarray(x, dtype=float); rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(reps, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# --------------------------------------------------------------------------- tree
def cmd_tree(args):
    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cpu" if args.tiny else args.device); dtype = torch.float32 if args.tiny else torch.bfloat16
    tok, model = load(args.base, args.tiny, dev, dtype, revision=args.base_revision)
    if args.ckpt and not args.tiny:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
    bos = bos_ids(tok); E = model.get_input_embeddings().weight.detach(); emb_std = E.float().std().item()
    people = load_corpus(args.corpus, "train", args.n_people, args.min_each, args.seed)
    posts = load_posts(args.corpus, {c["post"] for p in people for s in ("train", "route", "check") for c in p[s]})
    cod = Coder(tok, posts, args.max_post_chars, args.max_r)
    ex = {s: [[e for e in (cod.comment(c) for c in p[s][: getattr(args, "max_" + s)]) if e] for p in people]
          for s in ("train", "route", "check")}
    P = len(people)
    print(f"{P} people; comments per person: train <= {args.max_train}, route <= {args.max_route}, check <= {args.max_check}; "
          f"{len(posts)} posts; BOS={bos}", flush=True)

    ids = enc(tok, INIT_TEXT); K = args.K or len(ids); ids = ([ids[0]] * (K - len(ids)) + ids)[-K:]
    z_init = (E[torch.tensor(ids, device=E.device)].float() / emb_std).cpu()
    all_train = [e for exs in ex["train"] for e in exs]
    print(f"root: training on {len(all_train)} comments (K={K})", flush=True)
    z_root = train_prompt(model, z_init, all_train, args, dev, bos, emb_std, args.steps_root, "root").cpu()
    nodes = [{"id": 0, "parent": None, "depth": 0, "people": list(range(P)), "z": z_root, "open": True, "split_order": None}]
    splits = []

    def train_child(z, members, steps, tag):
        exs = [e for i in members for e in ex["train"][i]]
        return train_prompt(model, z, exs, args, dev, bos, emb_std, steps, tag).cpu()

    while sum(1 for n in nodes if "children" not in n) < args.max_leaves:
        cand = [n for n in nodes if "children" not in n and n["open"] and len(n["people"]) >= args.min_people]
        if not cand:
            print("no open leaf is large enough; stopping", flush=True); break
        node = max(cand, key=lambda n: len(n["people"])); mem = node["people"]
        print(f"\nsplit node {node['id']} ({len(mem)} people, depth {node['depth']})", flush=True)
        if args.random_groups:   # control: same procedure, but people are split at random and never reassigned
            assign = torch.zeros(len(mem), dtype=torch.long)
            assign[torch.randperm(len(mem), generator=torch.Generator().manual_seed(args.seed + node["id"]))[: len(mem) // 2]] = 1
        else:
            G = person_gradients(model, node["z"], [ex["train"][i] for i in mem], args, dev, bos, emb_std)
            G = G - G.mean(0, keepdim=True)
            pc1 = torch.linalg.svd(G, full_matrices=False).Vh[0]; proj = G @ pc1
            assign = (proj > proj.median()).long()
        zs = [node["z"].clone(), node["z"].clone()]
        for rnd in range(1, args.rounds + 1):
            zs = [train_child(zs[k], [mem[i] for i in range(len(mem)) if assign[i] == k],
                              args.steps_child if rnd == 1 else args.steps_refine, f"node {node['id']} child {k} round {rnd}")
                  for k in (0, 1)]
            if args.random_groups:
                print(f"  round {rnd}: random groups, no reassignment", flush=True); continue
            S, _, _ = score_people(model, torch.stack(zs).to(dev) * emb_std, [ex["route"][i] for i in mem], dev, bos, args.score_bs, args.w)
            new = (S[:, 1] > S[:, 0]).long(); new = balance(new, S[:, 1] - S[:, 0], args.min_frac)
            moved = (new != assign).float().mean().item(); assign = new
            print(f"  round {rnd}: {moved:.1%} moved; sizes {int((assign == 0).sum())}/{int((assign == 1).sum())}", flush=True)
            if moved < 0.02:
                break
        zs = [train_child(zs[k], [mem[i] for i in range(len(mem)) if assign[i] == k], args.steps_refine,
                          f"node {node['id']} child {k} final") for k in (0, 1)]
        S, Vc, Rc = score_people(model, torch.stack([node["z"], *zs]).to(dev) * emb_std, [ex["check"][i] for i in mem], dev, bos,
                                 args.score_bs, args.w)
        a = assign.numpy(); rows = np.arange(len(mem))
        # own child vs the OTHER child, both trained equally: ~0 for groups without real structure. (Own child vs parent is
        # also reported, but it is inflated by the children's extra training, so it is not the test.)
        S, Vc, Rc = S.numpy(), Vc.numpy(), Rc.numpy()
        gain = S[rows, 1 + a] - S[rows, 2 - a]
        gv = Vc[rows, 1 + a] - Vc[rows, 2 - a]; gr = Rc[rows, 1 + a] - Rc[rows, 2 - a]
        m, lo, hi = boot_ci(gain, seed=args.seed); vp = boot_ci(S[rows, 1 + a] - S[:, 0], seed=args.seed)
        ok = args.random_groups or (m >= args.min_gain and lo > 0)   # the control always splits
        rec = {"node": node["id"], "people": len(mem), "sizes": [int((assign == 0).sum()), int((assign == 1).sum())],
               "check_gain_own_vs_other_child": [m, lo, hi], "verdict_nats_per_comment": float(gv.mean()),
               "reasons_nats_per_token": float(gr.mean()), "check_gain_own_child_vs_parent": vp, "accepted": bool(ok)}
        splits.append(rec)
        print(f"  check: own vs other child {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (verdict {gv.mean():+.4f} nats/comment, reasons "
              f"{gr.mean():+.4f} nats/token); own vs parent {vp[0]:+.4f} -> {'ACCEPT' if ok else 'reject (leaf closed)'}", flush=True)
        if not ok:
            node["open"] = False; continue
        node["children"] = []; node["split_order"] = len([s for s in splits if s["accepted"]])
        for k in (0, 1):
            c = {"id": len(nodes), "parent": node["id"], "depth": node["depth"] + 1, "z": zs[k], "open": True, "split_order": None,
                 "people": [mem[i] for i in range(len(mem)) if assign[i] == k]}
            nodes.append(c); node["children"].append(c["id"])

    leaves = [n for n in nodes if "children" not in n]
    print(f"\n{len(leaves)} leaves: sizes {[len(n['people']) for n in leaves]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"nodes": [{**n, "people": [people[i]["person"] for i in n["people"]]} for n in nodes], "splits": splits,
                "z_init": z_init, "emb_std": emb_std, "K": K, "bos": bos, "args": vars(args)}, args.out)
    Path(args.out).with_suffix(".splits.json").write_text(json.dumps({"splits": splits, "leaf_sizes": [len(n["people"]) for n in leaves]}, indent=1))
    print("saved", args.out, "(PRIVATE: maps pseudonymous people to leaves)")


# --------------------------------------------------------------------------- jury
def label_dist(model, softs, cod, post_ids, dev, bos, bs):
    """(n_posts, N, 5) verdict distribution of each voice: label log-probs renormalised over the 5 labels."""
    out = []
    for chunk in batches(post_ids, max(1, bs // len(LABELS))):
        exs = [(cod.prompt(p), l, len(l)) for p in chunk for l in cod.label_ids]
        v, _ = comment_terms(model, softs, exs, dev, bos)
        out.append(torch.softmax(v.float().cpu().view(len(chunk), len(LABELS), -1).transpose(1, 2), -1))
    return torch.cat(out)


def jsd(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (np.log(a + 1e-12) - np.log(b + 1e-12))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def leaves_after(nodes, s):
    """Leaf ids of the tree after its first s accepted splits."""
    by = {n["id"]: n for n in nodes}; out = []

    def walk(i):
        n = by[i]
        if n.get("children") and n["split_order"] is not None and n["split_order"] <= s:
            for c in n["children"]:
                walk(c)
        else:
            out.append(i)
    walk(0)
    return out


def cmd_jury(args):
    torch.manual_seed(args.seed)
    dev = torch.device("cpu" if args.tiny else args.device); dtype = torch.float32 if args.tiny else torch.bfloat16
    tok, model = load(args.base, args.tiny, dev, dtype, revision=args.base_revision)
    bos = bos_ids(tok); ck = torch.load(args.tree, weights_only=False); emb_std = ck["emb_std"]
    nodes = ck["nodes"]; leaves = [n for n in nodes if "children" not in n]; L = len(leaves)
    n_split = max([n["split_order"] or 0 for n in nodes])
    print(f"tree: {len(nodes)} nodes, {L} leaves, {n_split} accepted splits", flush=True)
    rng = random.Random(args.seed)

    # ---- held-out posts: real verdict distributions
    posts = load_posts(args.corpus)
    ev = [p for p in posts.values() if p["split"] == "eval" and sum(p["verdicts_all_commenters"].values()) >= args.min_verdicts]
    rng.shuffle(ev); ev = ev[: args.n_posts]; ids = [p["post"] for p in ev]
    real = np.array([[p["verdicts_all_commenters"][l] for l in LABELS] for p in ev], dtype=float)
    real /= real.sum(1, keepdims=True)
    cod = Coder(tok, posts, args.max_post_chars, args.max_r)
    d = emb_std
    voices = {"no prompt": torch.zeros(1, 0, model.get_input_embeddings().weight.shape[1]),
              "written init prompt": ck["z_init"][None] * d, "root (one voice trained on everyone)": nodes[0]["z"][None] * d}
    res = {"tree": {"leaves": L, "accepted_splits": n_split, "leaf_sizes": [len(n["people"]) for n in leaves], "splits": ck["splits"]},
           "eval_posts": len(ev), "min_verdicts": args.min_verdicts}
    print(f"{len(ev)} eval posts with >= {args.min_verdicts} real verdicts", flush=True)
    base = {k: label_dist(model, s.to(dev), cod, ids, dev, bos, args.score_bs)[:, 0].numpy() for k, s in voices.items()}
    Wp = label_dist(model, written_softs(tok, model, [INIT_TEXT.replace("comments from r/AmItheAsshole.",
                    f"comments from r/AmItheAsshole by {w}.") for w in WRITTEN_PERSONAS]).to(dev), cod, ids, dev, bos, args.score_bs).numpy()
    Q = label_dist(model, torch.stack([n["z"] for n in leaves]).to(dev) * d, cod, ids, dev, bos, args.score_bs).numpy()   # (n,L,5)
    w = np.array([len(n["people"]) for n in leaves], dtype=float); w /= w.sum()
    preds = {**base, "jury (leaves weighted by people)": (Q * w[None, :, None]).sum(1), "jury (equal weights)": Q.mean(1),
             "written-persona jury (6 described commenters, equal weights)": Wp.mean(1)}
    contested = real.max(1) < 0.7
    res["verdict_distribution_match"] = {}
    for k, pr in preds.items():
        j = jsd(pr, real); ci = boot_ci(j, seed=args.seed)
        jc = boot_ci(j[contested], seed=args.seed) if contested.sum() > 1 else None
        res["verdict_distribution_match"][k] = {"JSD_all": ci, "JSD_contested": jc,
                                                "mean_p": dict(zip(LABELS, pr.mean(0).round(4).tolist()))}
        print(f"  {k:42s} JSD all {ci[0]:.4f} [{ci[1]:.4f}, {ci[2]:.4f}]" + (f" | contested ({contested.sum()}) {jc[0]:.4f}" if jc else ""), flush=True)
    res["real_mean_p"] = dict(zip(LABELS, real.mean(0).round(4).tolist())); res["contested_posts"] = int(contested.sum())
    jr = preds["jury (leaves weighted by people)"]; rr = preds["root (one voice trained on everyone)"]
    res["paired_JSD_root_minus_jury"] = boot_ci(jsd(rr, real) - jsd(jr, real), seed=args.seed)

    # ---- voices: spread, error correlation, inherited harshness
    yta = LABELS.index("YTA")
    def spread(X):   # error correlation in p(YTA) between voices, N_eff, and how far apart the voices are
        n = X.shape[1]; err = X[:, :, yta] - real[:, None, yta]
        off = float(np.corrcoef(err.T)[~np.eye(n, dtype=bool)].mean()) if n > 1 else 1.0
        return {"voices": n, "mean_offdiag_corr_of_pYTA_errors": off, "N_eff": float(n / (1 + (n - 1) * off)),
                "sd_across_voices_of_pYTA_mean_over_posts": float(X[:, :, yta].std(1).mean())}
    res["voices"] = spread(Q); res["written_personas"] = spread(Wp); off = res["voices"]["mean_offdiag_corr_of_pYTA_errors"]
    members = {x for n in leaves for x in n["people"]}
    people = {p["person"]: p for p in iter_jsonl(Path(args.corpus) / "people.jsonl") if p["person"] in members}
    real_rate = [np.mean([c["verdict"] == "YTA" for x in n["people"] if x in people
                          for c in people[x]["comments"] if c["split"] == "train" and c["verdict"]]) for n in leaves]
    voice_rate = Q[:, :, yta].mean(0)
    res["voices"]["leaf_real_YTA_rate"] = [float(x) for x in real_rate]; res["voices"]["leaf_voice_mean_pYTA"] = voice_rate.tolist()
    res["voices"]["corr_real_vs_voice_YTA_across_leaves"] = float(np.corrcoef(real_rate, voice_rate)[0, 1]) if L > 2 else None
    del people
    print(f"  voices: error corr {off:.3f}, N_eff {res['voices']['N_eff']:.2f}; leaf YTA real vs voice corr "
          f"{res['voices']['corr_real_vs_voice_YTA_across_leaves']}", flush=True)

    # ---- held-out people: route by route comments, score eval comments, as the tree grows
    hp = load_corpus(args.corpus, "heldout", args.n_heldout, args.min_each, args.seed)
    hposts = load_posts(args.corpus, {c["post"] for p in hp for s in ("route", "eval") for c in p[s]}); cod2 = Coder(tok, hposts, args.max_post_chars, args.max_r)
    rex = [[e for e in (cod2.comment(c) for c in p["route"][: args.max_route]) if e] for p in hp]
    eex = [[e for e in (cod2.comment(c) for c in p["eval"][: args.max_eval]) if e] for p in hp]
    allz = torch.stack([n["z"] for n in nodes]).to(dev) * d
    Sr, _, _ = score_people(model, allz, rex, dev, bos, args.score_bs, args.w)
    Se, Ve, Re = score_people(model, allz, eex, dev, bos, args.score_bs, args.w)
    curve = []
    for s in range(0, n_split + 1):
        lv = leaves_after(nodes, s); pick = torch.tensor(lv)[Sr[:, lv].argmax(1)]
        rows = torch.arange(len(hp))
        g = (Se[rows, pick] - Se[:, 0]).numpy(); gv = (Ve[rows, pick] - Ve[:, 0]).numpy(); gr = (Re[rows, pick] - Re[:, 0]).numpy()
        # routed leaf vs SHUFFLED routing (another held-out person's leaf, i.e. leaves in proportion to how often they are
        # picked): 0 if routing only finds the generally best leaf; > 0 only for person-specific fit.
        freq = torch.zeros(Se.shape[1]).index_add_(0, pick, torch.ones(len(pick))) / len(pick)
        ga = (Se[rows, pick] - (Se * freq[None]).sum(1)).numpy()
        curve.append({"leaves": len(lv), "gain_vs_root": boot_ci(g, seed=args.seed), "gain_vs_shuffled_routing": boot_ci(ga, seed=args.seed),
                      "verdict_nats_per_comment_vs_root": float(gv.mean()), "reasons_nats_per_token_vs_root": float(gr.mean())})
        print(f"  held-out people, {len(lv):3d} leaves: own leaf vs shuffled routing {curve[-1]['gain_vs_shuffled_routing'][0]:+.4f} "
              f"[{curve[-1]['gain_vs_shuffled_routing'][1]:+.4f}, {curve[-1]['gain_vs_shuffled_routing'][2]:+.4f}]; vs root "
              f"{curve[-1]['gain_vs_root'][0]:+.4f}", flush=True)
    res["heldout_people"] = {"n": len(hp), "coverage_curve": curve}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))
    print("saved", args.out, "(aggregates only)")


# --------------------------------------------------------------------------- fake corpus (smoke test)
def cmd_fake(args):
    r = random.Random(0); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    splits = ["train"] * 6 + ["route", "check"] + ["eval"] * 2
    posts = [{"post": f"p{i}", "split": splits[i % 10], "title": f"AITA for thing {i}?", "text": "I did a thing. " * r.randint(3, 20),
              "verdicts_all_commenters": {l: r.randint(0, 30) for l in LABELS}} for i in range(200)]
    by = {s: [p for p in posts if p["split"] == s] for s in ("train", "route", "check", "eval")}
    reasons = ["You were fine.", "That was rude of you.", "Everyone here is wrong.", "Nobody is to blame.", "Need more info."]
    with open(out / "people.jsonl", "w") as f:
        for i in range(args.n_people):
            lean = r.random()
            cs = []
            for s, n in (("train", 12), ("route", 4), ("check", 4), ("eval", 4)):
                for p in r.sample(by[s], n):
                    v = "YTA" if r.random() < lean else r.choice(LABELS)
                    cs.append({"post": p["post"], "t": 0, "verdict": v, "text": f"{v}. {r.choice(reasons)}", "split": s})
            f.write(json.dumps({"person": f"h{i:04d}", "role": "heldout" if i % 5 == 0 else "train", "comments": cs}) + "\n")
    with open(out / "posts.jsonl", "w") as f:
        for p in posts:
            f.write(json.dumps(p) + "\n")
    print("fake corpus at", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--corpus", required=True); p.add_argument("--out", required=True)
        p.add_argument("--base", default=DEFAULT_BASE); p.add_argument("--base_revision", default=None)
        p.add_argument("--tiny", action="store_true"); p.add_argument("--device", default="cuda"); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--w", type=float, default=1.0, help="weight of the verdict term vs the per-token reasons term")
        p.add_argument("--max_post_chars", type=int, default=2000); p.add_argument("--max_r", type=int, default=128, help="max reasons tokens")
        p.add_argument("--min_each", type=int, default=3, help="min verdict comments per person in each split")
        p.add_argument("--max_route", type=int, default=8); p.add_argument("--score_bs", type=int, default=16)

    p = sub.add_parser("tree"); common(p)
    p.add_argument("--n_people", type=int, default=2000); p.add_argument("--max_train", type=int, default=32)
    p.add_argument("--max_check", type=int, default=8); p.add_argument("--K", type=int, default=None)
    p.add_argument("--max_leaves", type=int, default=8); p.add_argument("--min_people", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3); p.add_argument("--min_frac", type=float, default=0.2)
    p.add_argument("--min_gain", type=float, default=0.01, help="nats (score units) per person on check comments")
    p.add_argument("--steps_root", type=int, default=400); p.add_argument("--steps_child", type=int, default=150)
    p.add_argument("--steps_refine", type=int, default=75); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-2); p.add_argument("--log", type=int, default=50)
    p.add_argument("--proj", type=int, default=256); p.add_argument("--grad_comments", type=int, default=4)
    p.add_argument("--ckpt", action="store_true", help="gradient checkpointing (saves memory)")
    p.add_argument("--random_groups", action="store_true",
                   help="CONTROL: split people at random (halves, never reassigned, always accepted), same training otherwise")
    p = sub.add_parser("jury"); common(p)
    p.add_argument("--tree", required=True); p.add_argument("--n_posts", type=int, default=2000)
    p.add_argument("--min_verdicts", type=int, default=20); p.add_argument("--n_heldout", type=int, default=1000)
    p.add_argument("--max_eval", type=int, default=8)
    p = sub.add_parser("fake"); p.add_argument("--out", required=True); p.add_argument("--n_people", type=int, default=60)
    args = ap.parse_args()
    {"tree": cmd_tree, "jury": cmd_jury, "fake": cmd_fake}[args.cmd](args)


if __name__ == "__main__":
    main()
