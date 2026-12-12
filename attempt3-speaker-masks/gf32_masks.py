"""Speaker masks from lines in the finite plane GF(32) x GF(32).

Every weight matrix is cut into a 32 x 32 grid of blocks: input block alpha, output block beta (32 divides
1024, 2048 and 3072, so this works for every Qwen3-0.6B matrix). A speaker owns t parallel lines

    beta = s * alpha + c      (arithmetic in GF(32): + is XOR, * is polynomial multiplication mod x^5 + x^2 + 1)

with one slope s != 0 and t different intercepts c. Consequences (all checked in `selftest`):
  * load balance: in every output column beta the speaker owns exactly t blocks (and exactly t in every input row);
  * same slope, different intercepts: two speakers share no block;
  * different slopes: two speakers share exactly t*t blocks (each line of one meets each line of the other once);
  * batched inference is mixture-of-experts routing: for output block beta, line (s, c) uses input block
    alpha = s^-1 * (beta + c), so each token reads t blocks per output column, chosen by its speaker.

Run `python gf32_masks.py` for the self-test.
"""
import numpy as np

Q = 32
POLY = 0b100101  # x^5 + x^2 + 1, primitive over GF(2)

# exp/log tables (x is a generator because POLY is primitive)
EXP = np.zeros(2 * Q, dtype=np.int64)
LOG = np.full(Q, -1, dtype=np.int64)
_v = 1
for _i in range(Q - 1):
    EXP[_i] = _v
    LOG[_v] = _i
    _v <<= 1
    if _v & Q:
        _v ^= POLY
EXP[Q - 1:2 * (Q - 1)] = EXP[:Q - 1]


def gmul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    out = EXP[(LOG[np.maximum(a, 1)] + LOG[np.maximum(b, 1)]) % (Q - 1)]
    return np.where((a == 0) | (b == 0), 0, out)


def ginv(a):
    a = np.asarray(a)
    assert np.all(a != 0)
    return EXP[(Q - 1 - LOG[a]) % (Q - 1)]


def assign_codes(n_speakers, t, seed=0):
    """Give each speaker (slope s, t intercepts). Speakers sharing a slope get disjoint intercepts.

    Slopes 1..31 are used in a random order; each slope holds floor(32/t) speakers. Random order keeps slopes
    from lining up with any speaker attribute (e.g. party) by construction."""
    rng = np.random.default_rng(seed)
    per_slope = Q // t
    assert n_speakers <= (Q - 1) * per_slope, "not enough disjoint codes"
    slopes = rng.permutation(np.arange(1, Q))
    codes = []
    for s in slopes:
        cs = rng.permutation(Q)[:per_slope * t].reshape(per_slope, t)
        codes += [(int(s), tuple(int(c) for c in row)) for row in cs]
    order = rng.permutation(len(codes))[:n_speakers]
    return [codes[i] for i in order]


def block_mask(code):
    """(Q, Q) bool: [alpha, beta] owned by this speaker."""
    s, cs = code
    m = np.zeros((Q, Q), bool)
    alpha = np.arange(Q)
    for c in cs:
        m[alpha, gmul(s, alpha) ^ c] = True
    return m


def route(code):
    """(t, Q) int: for each of the speaker's lines and each output block beta, the input block alpha it reads."""
    s, cs = code
    beta = np.arange(Q)
    return np.stack([gmul(ginv(s), beta ^ c) for c in cs])


def weight_mask(code, d_in, d_out):
    """Expand the block mask to a full (d_in, d_out) weight mask."""
    return np.kron(block_mask(code), np.ones((d_in // Q, d_out // Q), bool))


def batched_delta(x, delta, speaker_codes):
    """Mixed-speaker batch: y[b] = x[b] @ (M_{speaker b} * delta), computed by routing, not by masking.

    x: (B, d_in); delta: (d_in, d_out); speaker_codes: list of B codes. Reference implementation: a real kernel
    groups tokens by (alpha, beta) and runs grouped GEMMs, as mixture-of-experts kernels do."""
    B, d_in = x.shape
    d_out = delta.shape[1]
    bi, bo = d_in // Q, d_out // Q
    xb = x.reshape(B, Q, bi)                                     # input blocks
    D = delta.reshape(Q, bi, Q, bo).transpose(0, 2, 1, 3)       # D[alpha, beta] is a (bi, bo) block
    A = np.stack([route(c) for c in speaker_codes])              # (B, t, Q): alpha per line and output block
    beta = np.arange(Q)
    xg = np.take_along_axis(xb[:, None, :, :], A[..., None], axis=2)   # (B, t, Q, bi): routed input blocks
    Dg = D[A, beta[None, None, :]]                                     # (B, t, Q, bi, bo): routed weight blocks
    y = np.einsum("btqi,btqio->bqo", xg, Dg)                           # sum over the t lines
    return y.reshape(B, d_out)


def selftest():
    # field axioms we rely on
    a = np.arange(1, Q)
    assert np.all(gmul(a, ginv(a)) == 1)
    assert len(set(EXP[:Q - 1].tolist())) == Q - 1, "POLY is not primitive"
    for x in range(Q):
        for y in range(Q):
            for z in (3, 17, 30):
                assert gmul(gmul(x, y), z) == gmul(x, gmul(y, z))
                assert gmul(x, y ^ z) == gmul(x, y) ^ gmul(x, z)

    t, n = 3, 100
    codes = assign_codes(n, t)
    masks = [block_mask(c) for c in codes]
    for m in masks:
        assert np.all(m.sum(0) == t) and np.all(m.sum(1) == t), "load balance"
    shared = np.array([[int((masks[i] & masks[j]).sum()) for j in range(n)] for i in range(n)])
    same = np.array([[codes[i][0] == codes[j][0] for j in range(n)] for i in range(n)])
    off = ~np.eye(n, dtype=bool)
    assert np.all(shared[off & same] == 0), "same slope must be disjoint"
    assert np.all(shared[off & ~same] == t * t), "different slopes meet t*t times"
    cover = np.mean(np.any(np.stack(masks), 0))

    # random block masks at the same density, for comparison
    rng = np.random.default_rng(1)
    k = t * Q
    rnd = [np.isin(np.arange(Q * Q), rng.choice(Q * Q, k, replace=False)).reshape(Q, Q) for _ in range(n)]
    rshared = np.array([[int((rnd[i] & rnd[j]).sum()) for j in range(n)] for i in range(n)])[off]
    rcol = np.stack([r.sum(0) for r in rnd])

    # batched routing == plain masked multiply, on a mixed batch
    d_in, d_out, B = 64, 96, 12
    x = rng.standard_normal((B, d_in))
    delta = rng.standard_normal((d_in, d_out))
    who = rng.choice(n, B)
    y_route = batched_delta(x, delta, [codes[w] for w in who])
    y_ref = np.stack([x[b] @ (weight_mask(codes[w], d_in, d_out) * delta) for b, w in enumerate(who)])
    err = np.abs(y_route - y_ref).max()
    assert err < 1e-9, err

    print(f"GF(32) with x^5+x^2+1: field checks OK")
    print(f"{n} speakers, {t} lines each: {t*Q} of {Q*Q} blocks = {t*Q/(Q*Q):.1%} density; "
          f"slopes used {len(set(c[0] for c in codes))}; grid covered by someone {cover:.1%}")
    print(f"pairwise shared blocks, lines:  same slope 0 ({int((off & same).sum()//2)} pairs), "
          f"different slope exactly {t*t} ({int((off & ~same).sum()//2)} pairs)")
    print(f"pairwise shared blocks, random: mean {rshared.mean():.1f}, sd {rshared.std():.1f}, "
          f"range {rshared.min()}-{rshared.max()}")
    print(f"blocks per output column, lines: always {t};  random: {rcol.min()}-{rcol.max()} "
          f"(mean {rcol.mean():.1f})")
    print(f"batched routing vs masked multiply on a mixed batch of {B} speakers: max error {err:.1e}  OK")
    print(f"extra compute per token with routing: {t}/{Q} of a dense multiply = {t/Q:.1%}")


if __name__ == "__main__":
    selftest()
