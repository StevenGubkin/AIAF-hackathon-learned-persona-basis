"""Correctness checks for masks.py on a tiny random Qwen3 (CPU): python check_masks.py"""
import argparse, torch, numpy as np
import masks as M

a = argparse.Namespace(tiny=True, model=None)
torch.manual_seed(0)
model = M.load_model(a, "cpu")
ref = M.load_model(a, "cpu")  # identical copy (same seed) for the base check
ctx = M.Ctx()
n = 5
M.wrap(model, "lines", n, 7, ctx)
masks, codes = M.build_codes("lines", n, 0)
ctx.masks = masks
ids = torch.randint(0, 1000, (2, 16))
lin = [m for m in model.modules() if isinstance(m, M.MaskedLinear)]
params = [m.delta for m in lin]
opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)

# 1. train speaker 2 only: delta must change only inside speaker 2's blocks
ctx.speaker = 2
for _ in range(3):
    model(input_ids=ids, labels=ids).loss.backward(); opt.step(); opt.zero_grad()
for m in lin:
    o, i = m.delta.shape
    blk = (m.delta.detach().abs().view(M.Q, o // M.Q, M.Q, i // M.Q).sum((1, 3)) > 0).float()
    assert torch.equal(blk, masks[2]), "changed outside speaker 2's blocks"
print("1 ok: only speaker 2's blocks changed (", int(masks[2].sum()), "of", M.Q * M.Q, "blocks )")

# 2. base path == untouched checkpoint
ctx.speaker = None
with torch.no_grad():
    assert torch.allclose(model(input_ids=ids).logits, ref(input_ids=ids).logits, atol=1e-6)
print("2 ok: base model unchanged")

# 3. speaker k forward == merged weights W0 + mask_k * delta (k=2 trained, k=0 shares 9 blocks if slopes differ)
for k in (2, 0):
    ctx.speaker = k
    with torch.no_grad():
        y = model(input_ids=ids).logits
        for (name, p_ref), m in zip([(nm, p) for nm, p in ref.named_modules() if nm.split('.')[-1] in M.TARGETS], lin):
            o, i = m.weight.shape
            full = masks[k].repeat_interleave(o // M.Q, 0).repeat_interleave(i // M.Q, 1)
            p_ref.weight.copy_(m.weight + full * m.delta)
        y_ref = ref(input_ids=ids).logits
    assert torch.allclose(y, y_ref, atol=1e-5), (k, (y - y_ref).abs().max())
    # restore ref
    ref = M.load_model(a, "cpu")
print("3 ok: routed forward == merged weights, for the trained speaker and for another speaker")
print("shared blocks between speakers 2 and 0:", int((masks[2] * masks[0]).sum()), "| codes", codes[2], codes[0])
