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


def activation_proxy(model, softs, cod, post_ids, dev, bos, bs):
    """Per post: spread of the voices' final hidden states at the end of the prompt (where the verdict is about to be written).
    Returns (n,) mean pairwise cosine distance of the raw states and (n,) mean pairwise JSD of the full next-token distributions
    (the states read through the shared output layer). With soft-prompt leaves all weights are shared, so the states are in one
    coordinate system."""
    W = model.get_output_embeddings(); cos, js = [], []
    for chunk in batches(post_ids, max(1, bs // softs.shape[0])):
        batch = make_batch([(cod.prompt(p), cod.label_ids[0]) for p in chunk], dev)
        with torch.no_grad():
            h = hidden_for(model, softs, batch, bos)[:, :, 0, :].float()           # (B,N,d) state predicting the first answer token
            hn = torch.nn.functional.normalize(h, dim=-1); N = h.shape[1]
            c = 1 - hn @ hn.transpose(1, 2); off = ~torch.eye(N, dtype=torch.bool, device=h.device)
            cos.append((c[:, off].mean(-1) if N > 1 else c[:, 0, 0]).cpu())
            lp = torch.log_softmax(W(h.to(W.weight.dtype)).float(), -1); pr = lp.exp()
            m = (pr[:, :, None] + pr[:, None]) / 2; lm = torch.log(m + 1e-12)
            j = 0.5 * ((pr[:, :, None] * (lp[:, :, None] - lm)).sum(-1) + (pr[:, None] * (lp[:, None] - lm)).sum(-1))
            js.append((j[:, off].mean(-1) if N > 1 else j[:, 0, 0]).cpu())
    return torch.cat(cos).numpy(), torch.cat(js).numpy()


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


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(-1)


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1]) if len(x) > 2 else float("nan")


def auroc(score, pos):
    pos = np.asarray(pos, bool); n1, n0 = pos.sum(), (~pos).sum()
    return float((rank(score)[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def boot_stat(f, n, reps=1000, seed=0):
    """f(idx) -> float on a resample of posts; (estimate, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed); est = f(np.arange(n))
    draws = np.array([f(rng.integers(0, n, n)) for _ in range(reps)]); draws = draws[np.isfinite(draws)]
    return [float(est), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if len(draws) else [est, None, None]


def catch_rate(score, contested, frac):
    """Defer the top `frac` of posts by predicted contestedness: share of truly contested posts caught."""
    k = max(1, int(round(frac * len(score)))); top = np.argsort(-score)[:k]
    return float(contested[top].sum() / max(1, contested.sum()))


YTA_I, NTA_I = LABELS.index("YTA"), LABELS.index("NTA")


def shape_report(name, mix, within, real, root_H, contested, seed, sd_pyta=None):
    """How well one predictor set foresees the shape of the real distribution on each post."""
    H_real = entropy(real); H_mix = entropy(mix); between = H_mix - within
    polar_real = 4 * real[:, NTA_I] * real[:, YTA_I]; polar_pred = 4 * mix[:, NTA_I] * mix[:, YTA_I]
    resid = H_real - np.polyval(np.polyfit(root_H, H_real, 1), root_H)   # real disagreement the root's own entropy misses
    n = len(real); out = {"name": name}
    out["spearman_H_pred_vs_real"] = boot_stat(lambda i: spearman(H_mix[i], H_real[i]), n, seed=seed)
    out["auroc_contested_by_H_pred"] = boot_stat(lambda i: auroc(H_mix[i], contested[i]), n, seed=seed)
    out["defer_catch_rate"] = {f"{int(f * 100)}%": catch_rate(H_mix, contested, f) for f in (0.1, 0.2, 0.3, 0.5)}
    out["mean_H_pred_over_real_on_contested"] = float(H_mix[contested].mean() / max(H_real[contested].mean(), 1e-9)) if contested.any() else None
    out["mean_between_voice_MI"] = float(between.mean()); out["mean_within_voice_H"] = float(within.mean())
    out["spearman_between_vs_real_H"] = boot_stat(lambda i: spearman(between[i], H_real[i]), n, seed=seed)
    out["spearman_between_vs_real_H_beyond_root"] = boot_stat(lambda i: spearman(between[i], resid[i]), n, seed=seed)
    out["auroc_contested_by_between"] = boot_stat(lambda i: auroc(between[i], contested[i]), n, seed=seed)
    out["spearman_polarisation_pred_vs_real"] = boot_stat(lambda i: spearman(polar_pred[i], polar_real[i]), n, seed=seed)
    if sd_pyta is not None:
        out["spearman_sd_pYTA_across_voices_vs_real_polarisation"] = boot_stat(lambda i: spearman(sd_pyta[i], polar_real[i]), n, seed=seed)
    print(f"    {name:44s} rho(H) {out['spearman_H_pred_vs_real'][0]:+.3f}  AUROC {out['auroc_contested_by_H_pred'][0]:.3f}  "
          f"defer 20%->{out['defer_catch_rate']['20%']:.2f}  between-MI {out['mean_between_voice_MI']:.4f}  "
          f"rho(between, real H beyond root) {out['spearman_between_vs_real_H_beyond_root'][0]:+.3f}", flush=True)
    return out


def cmd_jury(args):
    torch.manual_seed(args.seed)
    dev = torch.device("cpu" if args.tiny else args.device); dtype = torch.float32 if args.tiny else torch.bfloat16
    tok, model = load(args.base, args.tiny, dev, dtype, revision=args.base_revision)
    bos = bos_ids(tok); ck = torch.load(args.tree, weights_only=False); d = ck["emb_std"]
    nodes = ck["nodes"]; leaves = [n for n in nodes if "children" not in n]; L = len(leaves)
    leaf_idx = [nodes.index(n) for n in leaves]
    n_split = max([n["split_order"] or 0 for n in nodes])
    print(f"tree: {len(nodes)} nodes, {L} leaves, {n_split} accepted splits", flush=True)
    res = {"tree": {"leaves": L, "accepted_splits": n_split, "leaf_sizes": [len(n["people"]) for n in leaves], "splits": ck["splits"],
                    "random_groups": bool(ck["args"].get("random_groups"))}}
    posts = load_posts(args.corpus)

    # ---- held-out people (never used to build the tree): routing, coverage curve, and the jury's weights
    hp = load_corpus(args.corpus, "heldout", args.n_heldout, args.min_each, args.seed)
    cod = Coder(tok, posts, args.max_post_chars, args.max_r)
    rex = [[e for e in (cod.comment(c) for c in p["route"][: args.max_route]) if e] for p in hp]
    eex = [[e for e in (cod.comment(c) for c in p["eval"][: args.max_eval]) if e] for p in hp]
    allz = torch.stack([n["z"] for n in nodes]).to(dev) * d
    Sr, _, _ = score_people(model, allz, rex, dev, bos, args.score_bs, args.w)
    Se, Ve, Re = score_people(model, allz, eex, dev, bos, args.score_bs, args.w)
    curve = []; rows = torch.arange(len(hp)); per_person = {}
    print(f"held-out people: {len(hp)}", flush=True)
    for s in range(0, n_split + 1):
        lv = leaves_after(nodes, s); pick = torch.tensor(lv)[Sr[:, lv].argmax(1)]
        g = (Se[rows, pick] - Se[:, 0]).numpy(); gv = (Ve[rows, pick] - Ve[:, 0]).numpy(); gr = (Re[rows, pick] - Re[:, 0]).numpy()
        # own routed leaf vs SHUFFLED routing (another held-out person's leaf): 0 if routing only finds the generally best leaf
        freq = torch.zeros(Se.shape[1]).index_add_(0, pick, torch.ones(len(pick))) / len(pick)
        ga = (Se[rows, pick] - (Se * freq[None]).sum(1)).numpy(); per_person[f"gain_vs_shuffled_{len(lv)}"] = ga
        curve.append({"leaves": len(lv), "gain_vs_root": boot_ci(g, seed=args.seed), "gain_vs_shuffled_routing": boot_ci(ga, seed=args.seed),
                      "verdict_nats_per_comment_vs_root": float(gv.mean()), "reasons_nats_per_token_vs_root": float(gr.mean())})
        print(f"  {len(lv):3d} leaves: own leaf vs shuffled routing {curve[-1]['gain_vs_shuffled_routing'][0]:+.4f} "
              f"[{curve[-1]['gain_vs_shuffled_routing'][1]:+.4f}, {curve[-1]['gain_vs_shuffled_routing'][2]:+.4f}]; vs root "
              f"{curve[-1]['gain_vs_root'][0]:+.4f}", flush=True)
    res["heldout_people"] = {"n": len(hp), "coverage_curve": curve}
    final_pick = Sr[:, leaf_idx].argmax(1).numpy()
    nverd = np.array([sum(len(p[s]) for s in ("train", "route", "check", "eval")) for p in hp], dtype=float)
    w_verd = np.bincount(final_pick, weights=nverd, minlength=L) + 1e-9; w_verd /= w_verd.sum()
    w_ppl = np.array([len(n["people"]) for n in leaves], dtype=float); w_ppl /= w_ppl.sum()
    res["weights"] = {"heldout_verdict_share": w_verd.round(4).tolist(), "tree_people_share": w_ppl.round(4).tolist()}

    # ---- eval posts and two targets: all commenters, and regulars only (the population the leaves were learned from)
    rng = random.Random(args.seed)
    ev = [p for p in posts.values() if p["split"] == "eval" and sum(p["verdicts_all_commenters"].values()) >= args.min_verdicts]
    rng.shuffle(ev); ev = ev[: args.n_posts]; ids = [p["post"] for p in ev]; pos = {x: i for i, x in enumerate(ids)}
    real_all = np.array([[p["verdicts_all_commenters"][l] for l in LABELS] for p in ev], dtype=float)
    reg = np.zeros_like(real_all); members = {x for n in leaves for x in n["people"]}; rate = {n["id"]: [0, 0] for n in leaves}
    owner = {x: n["id"] for n in leaves for x in n["people"]}
    for p in iter_jsonl(Path(args.corpus) / "people.jsonl"):
        for c in p["comments"]:
            if c["verdict"] and c["post"] in pos:
                reg[pos[c["post"]], LABELS.index(c["verdict"])] += 1
            if p["person"] in members and c["split"] == "train" and c["verdict"]:
                rate[owner[p["person"]]][0] += c["verdict"] == "YTA"; rate[owner[p["person"]]][1] += 1
    targets = {"all_commenters": (real_all / real_all.sum(1, keepdims=True), np.ones(len(ev), bool)),
               "regulars_only": (reg / np.maximum(reg.sum(1, keepdims=True), 1), reg.sum(1) >= args.min_regulars)}
    res["eval_posts"] = {"n": len(ev), "min_verdicts": args.min_verdicts, "regulars_only_n": int(targets["regulars_only"][1].sum()),
                         "min_regulars": args.min_regulars, "benchmark_fingerprint": hashlib.sha1(" ".join(sorted(ids)).encode()).hexdigest()[:12]}
    print(f"{len(ev)} eval posts (>= {args.min_verdicts} verdicts); {res['eval_posts']['regulars_only_n']} with >= "
          f"{args.min_regulars} regulars' verdicts", flush=True)

    # ---- every voice's verdict distribution on every eval post
    voices = {"no prompt": torch.zeros(1, 0, model.get_input_embeddings().weight.shape[1]),
              "written init prompt": ck["z_init"][None] * d, "root (one voice trained on everyone)": nodes[0]["z"][None] * d}
    base = {k: label_dist(model, v.to(dev), cod, ids, dev, bos, args.score_bs)[:, 0].numpy() for k, v in voices.items()}
    Wp = label_dist(model, written_softs(tok, model, [INIT_TEXT.replace("comments from r/AmItheAsshole.",
                    f"comments from r/AmItheAsshole by {w}.") for w in WRITTEN_PERSONAS]).to(dev), cod, ids, dev, bos, args.score_bs).numpy()
    Q = label_dist(model, torch.stack([n["z"] for n in leaves]).to(dev) * d, cod, ids, dev, bos, args.score_bs).numpy()   # (n,L,5)
    juries = {"jury (held-out verdict share)": (Q, w_verd), "jury (tree people share)": (Q, w_ppl), "jury (equal weights)": (Q, np.full(L, 1 / L)),
              "written-persona jury (equal weights)": (Wp, np.full(Wp.shape[1], 1 / Wp.shape[1]))}
    mixes = {k: (X * w[None, :, None]).sum(1) for k, (X, w) in juries.items()}
    within = {k: (entropy(X) * w[None]).sum(1) for k, (X, w) in juries.items()}
    preds = {**base, **mixes}

    res["targets"] = {}
    for tname, (real, keep) in targets.items():
        if keep.sum() < 10:
            print(f"  target {tname}: too few posts ({keep.sum()}); skipped", flush=True); continue
        r = real[keep]; contested = r.max(1) < 0.7; t = {"posts": int(keep.sum()), "contested": int(contested.sum()),
                                                         "real_mean_p": dict(zip(LABELS, r.mean(0).round(4).tolist()))}
        print(f"\n  target: {tname} ({keep.sum()} posts, {contested.sum()} contested)", flush=True)
        t["verdict_distribution_match"] = {}
        for k, pr in preds.items():
            j = jsd(pr[keep], r)
            t["verdict_distribution_match"][k] = {"JSD_all": boot_ci(j, seed=args.seed),
                                                  "JSD_contested": boot_ci(j[contested], seed=args.seed) if contested.sum() > 1 else None,
                                                  "mean_p": dict(zip(LABELS, pr[keep].mean(0).round(4).tolist()))}
            print(f"    {k:44s} JSD {t['verdict_distribution_match'][k]['JSD_all'][0]:.4f}", flush=True)
        print("  predicting the shape (H = entropy of the verdict distribution; between = jury entropy - mean voice entropy):", flush=True)
        root = base["root (one voice trained on everyone)"][keep]; root_H = entropy(root)
        t["shape"] = [shape_report("root (one voice)", root, root_H, r, root_H, contested, args.seed)]
        for k, (X, w) in juries.items():
            t["shape"].append(shape_report(k, mixes[k][keep], within[k][keep], r, root_H, contested, args.seed, X[keep][:, :, YTA_I].std(1)))
        res["targets"][tname] = t

    if args.activation_proxy:   # MOONSHOT.md: can the spread of the leaves' final activations stand in for their answers' spread?
        cosd, jsn = activation_proxy(model, torch.stack([n["z"] for n in leaves]).to(dev) * d, cod, ids, dev, bos, args.score_bs)
        mi = entropy(mixes["jury (equal weights)"]) - entropy(Q).mean(1)   # the leaves' actual verdict disagreement (equal weights)
        H_real = entropy(targets["all_commenters"][0]); n = len(ids)
        res["activation_proxy"] = {
            f"{name}_vs_{tgt}": boot_stat(lambda i, x=x, y=y: spearman(x[i], y[i]), n, seed=args.seed)
            for name, x in (("raw_cosine_spread", cosd), ("next_token_JSD_spread", jsn))
            for tgt, y in (("leaves_verdict_MI", mi), ("real_entropy", H_real))}
        print("\n  activation proxy (Spearman over posts):", flush=True)
        for k, v in res["activation_proxy"].items():
            print(f"    {k:45s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]", flush=True)

    # ---- voices: error correlation, N_eff, inherited harshness
    real = targets["all_commenters"][0]
    def spread(X):
        n = X.shape[1]; err = X[:, :, YTA_I] - real[:, None, YTA_I]
        off = float(np.corrcoef(err.T)[~np.eye(n, dtype=bool)].mean()) if n > 1 else 1.0
        return {"voices": n, "mean_offdiag_corr_of_pYTA_errors": off, "N_eff": float(n / (1 + (n - 1) * off)),
                "sd_across_voices_of_pYTA_mean_over_posts": float(X[:, :, YTA_I].std(1).mean())}
    res["voices"] = spread(Q); res["written_personas"] = spread(Wp)
    real_rate = [rate[n["id"]][0] / max(rate[n["id"]][1], 1) for n in leaves]; voice_rate = Q[:, :, YTA_I].mean(0)
    res["voices"]["leaf_real_YTA_rate"] = [float(x) for x in real_rate]; res["voices"]["leaf_voice_mean_pYTA"] = voice_rate.tolist()
    res["voices"]["corr_real_vs_voice_YTA_across_leaves"] = float(np.corrcoef(real_rate, voice_rate)[0, 1]) if L > 2 else None
    print(f"\n  voices: error corr {res['voices']['mean_offdiag_corr_of_pYTA_errors']:.3f}, N_eff {res['voices']['N_eff']:.2f} "
          f"(written personas {res['written_personas']['N_eff']:.2f}); leaf YTA real vs voice corr "
          f"{res['voices']['corr_real_vs_voice_YTA_across_leaves']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))
    np.savez(Path(args.out).with_suffix(".perpost.npz"), real_all=targets["all_commenters"][0], reg=reg, Q=Q, Wp=Wp, w_verd=w_verd,
             root=base["root (one voice trained on everyone)"], **per_person)
    print("saved", args.out, "(aggregates only) and", Path(args.out).with_suffix(".perpost.npz"), "(per post / per held-out person: keep private)")


def cmd_compare(args):
    """Real tree minus random-groups tree, paired over the same eval posts and held-out people (bootstrap)."""
    a, b = np.load(args.real), np.load(args.random)
    assert np.allclose(a["real_all"], b["real_all"]), "the two jury runs must use the same eval posts (same corpus and seed)"
    real = a["real_all"]; contested = real.max(1) < 0.7; H_real = entropy(real); n = len(real); out = {}

    def between(z):
        mix = (z["Q"] * z["w_verd"][None, :, None]).sum(1)
        return entropy(mix) - (entropy(z["Q"]) * z["w_verd"][None]).sum(1)
    Ba, Bb = between(a), between(b)
    out["between_voice_MI_contested_real_minus_random"] = boot_stat(lambda i: Ba[i][contested[i]].mean() - Bb[i][contested[i]].mean(), n, seed=args.seed)
    out["spearman_between_vs_real_H_real_minus_random"] = boot_stat(lambda i: spearman(Ba[i], H_real[i]) - spearman(Bb[i], H_real[i]), n, seed=args.seed)
    out["auroc_contested_by_between_real_minus_random"] = boot_stat(lambda i: auroc(Ba[i], contested[i]) - auroc(Bb[i], contested[i]), n, seed=args.seed)
    ka = sorted(k for k in a.files if k.startswith("gain_vs_shuffled_")); kb = sorted(k for k in b.files if k.startswith("gain_vs_shuffled_"))
    if ka and kb and len(a[ka[-1]]) == len(b[kb[-1]]):
        ga, gb = a[ka[-1]], b[kb[-1]]
        out["heldout_own_leaf_vs_shuffled_real_minus_random"] = boot_stat(lambda i: ga[i].mean() - gb[i].mean(), len(ga), seed=args.seed)
    for k, v in out.items():
        print(f"  {k:55s} " + (f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" if v[1] is not None else f"{v[0]} (undefined: e.g. no contested posts)"))
    Path(args.out).write_text(json.dumps(out, indent=1)); print("saved", args.out)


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
    p.add_argument("--min_regulars", type=int, default=10, help="min regulars' verdicts on a post for the regulars-only target")
    p.add_argument("--activation_proxy", action="store_true",
                   help="also test whether the spread of the leaves' final activations predicts their verdict disagreement (MOONSHOT.md)")
    p = sub.add_parser("compare", help="real tree minus random-groups tree (paired)")
    p.add_argument("--real", required=True); p.add_argument("--random", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("fake"); p.add_argument("--out", required=True); p.add_argument("--n_people", type=int, default=60)
    args = ap.parse_args()
    {"tree": cmd_tree, "jury": cmd_jury, "fake": cmd_fake, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
