"""Speaker voices on frozen Qwen3-0.6B: GF(32) line masks vs random block masks vs per-speaker LoRA.

Modes (--mode):
  lines   every attention/MLP matrix is cut into a 32x32 block grid; speaker k owns 3 parallel lines
          beta = s*alpha + c over GF(32) (gf32_masks.py). One shared trainable delta, zero-initialised;
          speaker k's weights = W0 + mask_k * delta. Same code in every matrix.
  blocks  same, but speaker k owns 96 random blocks (same density, 9.4%).
  lora    per-speaker LoRA, rank 7 on the same 7 matrices (~4.4M parameters per speaker = same total storage).

Training: each optimizer step takes --spk_per_step speakers, one micro-batch each (one speaker per micro-batch,
gradients accumulated), so overlapping codes are fit jointly. No weight decay.
Evaluation: mean next-token loss of every eval speaker's held-out (latest) speeches under every trained speaker's
code, plus the base model (no code) -> loss matrix, written to <out>/results.json.

usage: python masks.py --mode lines --data data/tokens.pt --out runs/lines --lr 1e-4
       python masks.py --tiny ...   (random 2-layer Qwen3 on CPU, smoke test)
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gf32_masks import Q, assign_codes, block_mask

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Ctx:
    speaker = None   # index of the active trained speaker, or None for the base model
    masks = None     # (n_spk, Q, Q) float tensor, masks[k][beta_out, alpha_in]


class MaskedLinear(nn.Module):
    def __init__(self, base, mode, n_spk, rank, ctx):
        super().__init__()
        assert base.bias is None
        self.weight = base.weight
        self.weight.requires_grad_(False)
        self.mode, self.ctx = mode, ctx
        out_f, in_f = self.weight.shape
        assert out_f % Q == 0 and in_f % Q == 0, (out_f, in_f)
        if mode in ("lines", "blocks"):
            self.delta = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.float32, device=self.weight.device))
        else:
            g = torch.Generator().manual_seed(1234 + out_f * 7 + in_f)
            self.A = nn.Parameter((torch.randn(n_spk, rank, in_f, generator=g) / math.sqrt(in_f)).to(self.weight.device))
            self.B = nn.Parameter(torch.zeros(n_spk, out_f, rank, device=self.weight.device))
            self.scale = 2.0  # alpha = 2 * rank

    def forward(self, x):
        k, w = self.ctx.speaker, self.weight
        if k is None:
            return F.linear(x, w)
        if self.mode == "lora":
            h = F.linear(x, self.A[k].to(x.dtype))
            return F.linear(x, w) + self.scale * F.linear(h, self.B[k].to(x.dtype))
        out_f, in_f = w.shape
        m = self.ctx.masks[k]
        d = (self.delta.view(Q, out_f // Q, Q, in_f // Q) * m[:, None, :, None]).view(out_f, in_f)
        return F.linear(x, w + d.to(w.dtype))


def build_codes(mode, n, seed):
    """(n, Q, Q) float masks indexed [beta_out, alpha_in]; plus a JSON-able description."""
    if mode == "lines":
        codes = assign_codes(n, 3, seed=seed)
        m = np.stack([block_mask(c).T for c in codes])
        return torch.tensor(m, dtype=torch.float32), [list(map(int, [c[0], *c[1]])) for c in codes]
    rng = np.random.default_rng(seed)
    ms = []
    for _ in range(n):
        x = np.zeros(Q * Q, bool); x[rng.choice(Q * Q, 3 * Q, replace=False)] = True
        ms.append(x.reshape(Q, Q).T)
    return torch.tensor(np.stack(ms), dtype=torch.float32), None


def load_model(a, dev):
    from transformers import AutoModelForCausalLM, Qwen3Config
    if a.tiny:
        cfg = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=32, tie_word_embeddings=True,
                          max_position_embeddings=1024)
        torch.manual_seed(0)
        return AutoModelForCausalLM.from_config(cfg).to(dev)
    try:
        return AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev)


def wrap(model, mode, n_spk, rank, ctx):
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(parent, name):
                    setattr(parent, name, MaskedLinear(getattr(parent, name), mode, n_spk, rank, ctx)); n += 1
    return n


def seq_losses(model, ids):
    """Mean next-token loss per sequence. ids: (b, T) long."""
    logits = model(input_ids=ids).logits[:, :-1].float()
    l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none")
    return l.view(ids.size(0), -1).mean(1)


@torch.no_grad()
def evaluate(model, ctx, data, train_spk, eval_spk, n_seq, bs, dev, codes=None, split="eval"):
    """L[c, j] = mean loss of eval speaker j's held-out text under code c (c = len(train_spk) means base model)."""
    model.eval()
    codes = list(range(len(train_spk))) + [None] if codes is None else codes
    X = torch.cat([data[split][s][:n_seq] for s in eval_spk]).long()
    owner = np.repeat(np.arange(len(eval_spk)), [min(n_seq, len(data[split][s])) for s in eval_spk])
    L = np.zeros((len(codes), len(eval_spk)))
    t0 = time.time()
    for ci, c in enumerate(codes):
        ctx.speaker = c
        per = torch.cat([seq_losses(model, X[i:i + bs].to(dev)).cpu() for i in range(0, len(X), bs)]).numpy()
        L[ci] = np.bincount(owner, per, minlength=len(eval_spk)) / np.bincount(owner, minlength=len(eval_spk))
        if ci % 10 == 0:
            print(f"  eval code {ci + 1}/{len(codes)}  {time.time() - t0:.0f}s", flush=True)
    ctx.speaker = None
    model.train()
    return L


PROMPTS = ["Mr. President, I rise today to", "Madam Speaker, the American people", "Mr. President, let me be clear:"]
PHRASES = [("Mr. President, the problem is that the", " millionaires and billionaires"),
           ("Mr. President, the problem is that the", " pro-life movement"),
           ("Mr. President, the problem is that the", " federal deficit"),
           ("Mr. President, the problem is that the", " working families"),
           ("Mr. President, the problem is that the", " big government")]


@torch.no_grad()
def generate(model, ctx, a, train_spk, dev):
    """Sampled continuations for a few named speakers (and the base model), for reading by eye."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model.eval()
    who = [s for s in a.gen.split(",") if s in train_spk]
    out = {}
    for s in who + [None]:
        ctx.speaker = None if s is None else train_spk.index(s)
        key = s or "base"
        out[key] = {}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.to(dev).repeat(a.gen_n, 1)
            torch.manual_seed(0)
            g = model.generate(ids, max_new_tokens=a.gen_tokens, do_sample=True, temperature=0.8, top_p=0.95,
                               pad_token_id=tok.eos_token_id)
            out[key][p] = [tok.decode(x[ids.shape[1]:], skip_special_tokens=True) for x in g]
        print(f"--- {key}: {out[key][PROMPTS[0]][0][:300]!r}", flush=True)
    ctx.speaker = None
    model.train()
    return out


@torch.no_grad()
def phrase_probe(model, ctx, a, train_spk, dev):
    """log p(phrase | prefix) under every trained speaker's code and the base model."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model.eval()
    res = {}
    for pre, ph in PHRASES:
        p_ids = tok(pre).input_ids; f_ids = tok(ph).input_ids
        ids = torch.tensor([p_ids + f_ids], device=dev)
        vals = []
        for k in list(range(len(train_spk))) + [None]:
            ctx.speaker = k
            lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
            tgt = ids[0, 1:]
            vals.append(float(lp[len(p_ids) - 1:, :].gather(1, tgt[len(p_ids) - 1:, None]).sum()))
        res[ph.strip()] = vals  # one per trained speaker, then base
    ctx.speaker = None
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lines", "blocks", "lora"], required=True)
    ap.add_argument("--data", default="data/tokens.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=7)
    ap.add_argument("--spk_per_step", type=int, default=8)
    ap.add_argument("--mb", type=int, default=8, help="sequences per micro-batch (one speaker)")
    ap.add_argument("--train_tokens", type=int, default=0, help="cap per speaker (0 = all prepared)")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval_seqs", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--eval", choices=["full", "quick", "none"], default="full",
                    help="quick: first 20 trained speakers' codes + base on their VALIDATION text (end of training period), for LR pilots")
    ap.add_argument("--n_train", type=int, default=0, help="use only the first n trained speakers (smoke)")
    ap.add_argument("--n_eval_heldout", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True, help="save the trained delta/adapters (bf16) and codes to <out>/speakers.pt")
    ap.add_argument("--gen", default="S000033,K000105", help="comma-separated trained bioguides to sample text from")
    ap.add_argument("--gen_n", type=int, default=3, help="samples per prompt per speaker")
    ap.add_argument("--gen_tokens", type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    data = torch.load(a.data)
    train_spk = sorted(data["train"])
    if a.n_train:
        train_spk = train_spk[:a.n_train]
    held_spk = sorted(s for s, m in data["meta"].items() if m["split"] == "heldout")
    if a.n_eval_heldout >= 0:
        held_spk = held_spk[:a.n_eval_heldout]
    eval_spk = train_spk + held_spk
    n = len(train_spk)
    cap = a.train_tokens // data["seq"] if a.train_tokens else None
    train = {i: data["train"][s][:cap] if cap else data["train"][s] for i, s in enumerate(train_spk)}

    model = load_model(a, dev)
    ctx = Ctx()
    n_wrapped = wrap(model, a.mode, n, a.rank, ctx)
    code_desc = None
    if a.mode != "lora":
        masks, code_desc = build_codes(a.mode, n, a.seed)
        ctx.masks = masks.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    per_spk = (n_params / n if a.mode == "lora"
               else float(ctx.masks[0].mean()) * sum(m.delta.numel() for m in model.modules() if isinstance(m, MaskedLinear)))
    print(f"mode {a.mode}: wrapped {n_wrapped} matrices, trainable {n_params/1e6:.1f}M, "
          f"per speaker {per_spk/1e6:.2f}M, speakers {n} trained / {len(held_spk)} held-out, device {dev}", flush=True)

    tokens_per_step = a.spk_per_step * a.mb * data["seq"]
    total = sum(len(v) for v in train.values()) * data["seq"]
    steps = a.max_steps or max(1, total // tokens_per_step)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    # balanced sampling: cycle through shuffled speakers; each speaker walks through its own shuffled chunks
    spk_queue, chunk_pos, chunk_perm = [], {i: 0 for i in train}, {i: torch.randperm(len(train[i])) for i in train}

    def next_speaker():
        if not spk_queue:
            spk_queue.extend(random.sample(range(n), n))
        return spk_queue.pop()

    def next_batch(i):
        p, perm = chunk_pos[i], chunk_perm[i]
        idx = perm[(p + torch.arange(a.mb)) % len(perm)]
        chunk_pos[i] = p + a.mb
        return train[i][idx].long().to(dev)

    log, t0 = [], time.time()
    print(f"training {steps} steps x {tokens_per_step} tokens = {steps * tokens_per_step / 1e6:.1f}M tokens", flush=True)
    model.train()
    for step in range(steps):
        tot = 0.0
        for _ in range(a.spk_per_step):
            i = next_speaker()
            ctx.speaker = i
            ids = next_batch(i)
            loss = model(input_ids=ids, labels=ids).loss
            (loss / a.spk_per_step).backward()
            tot += loss.item() / a.spk_per_step
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ctx.speaker = None
        if step % 20 == 0 or step == steps - 1:
            el = time.time() - t0
            print(f"step {step}/{steps} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e} {el:.0f}s "
                  f"({(step + 1) * tokens_per_step / max(el, 1e-9) / 1e3:.1f}k tok/s)", flush=True)
            log.append(dict(step=step, loss=tot, time=el))
    train_time = time.time() - t0
    if a.save_weights:
        trained = {n_: p_.detach().to(torch.bfloat16).cpu() for n_, p_ in model.named_parameters() if p_.requires_grad}
        torch.save(dict(mode=a.mode, model=a.model, train_spk=train_spk, codes=code_desc,
                        masks=ctx.masks.cpu() if ctx.masks is not None else None, params=trained),
                   os.path.join(a.out, "speakers.pt"))
        print(f"saved {sum(v.numel() for v in trained.values())/1e6:.0f}M trained params (bf16) to {a.out}/speakers.pt", flush=True)

    res = dict(args=vars(a), train_spk=train_spk, held_spk=held_spk, eval_spk=eval_spk,
               meta={s: data["meta"][s] for s in eval_spk}, codes=code_desc, n_params=n_params,
               per_speaker_params=per_spk, log=log, train_time=train_time)
    if a.eval == "quick":
        k = min(20, n)
        codes = list(range(k)) + [None]
        L = evaluate(model, ctx, data, train_spk, train_spk[:k], a.eval_seqs, a.eval_bs, dev, codes=codes, split="val")
        own = np.diag(L[:k, :k]); base = L[k]; other = (L[:k, :k].sum(0) - own) / (k - 1)
        res.update(quick=dict(own=float(own.mean()), base=float(base.mean()), other=float(other.mean()),
                              gain_own=float((base - own).mean()), gap_other_minus_own=float((other - own).mean())))
        print("QUICK", json.dumps(res["quick"]), flush=True)
    elif a.eval == "full":
        L = evaluate(model, ctx, data, train_spk, eval_spk, a.eval_seqs, a.eval_bs, dev)
        res["L"] = L.tolist()  # rows: trained-speaker codes then base; columns: eval_spk
        own = np.array([L[i, i] for i in range(n)]); base = L[n, :n]
        other = (L[:n, :n].sum(0) - own) / (n - 1)
        acc = float(np.mean(L[:n, :n].argmin(0) == np.arange(n)))
        print(f"RESULT own {own.mean():.4f} other {other.mean():.4f} base {base.mean():.4f} "
              f"gap(other-own) {(other - own).mean():+.4f} gain(base-own) {(base - own).mean():+.4f} "
              f"attribution {acc:.2%}", flush=True)
    if not a.tiny and a.eval == "full":
        res["samples"] = generate(model, ctx, a, train_spk, dev)
        res["phrases"] = phrase_probe(model, ctx, a, train_spk, dev)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"))
    print(f"wrote {a.out}/results.json; train {train_time/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
