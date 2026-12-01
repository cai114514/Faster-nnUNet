"""
Fused deep-supervision DC_and_CE loss for the 2-class (background/foreground) case.

Replaces DeepSupervisionWrapper(DC_and_CE_loss(MemoryEfficientSoftDiceLoss, RobustCrossEntropyLoss))
on the NHWC path. The reference chain (compiled by upstream _build_loss) still spends ~4.6 ms/iter:
a scatter one-hot, a softmax, several elementwise passes and badly shaped reductions. The math here
is identical, closed-form, and runs as two Triton kernels per active scale:

forward, per element (logits x0, x1 adjacent in channels_last_3d, bias added in-kernel):
    p1 = softmax(x)[1]           (fp32)
    y  = (target == 1)
    partial sums:  sum(-log p_target)   (cross entropy, mean over all E elements)
                   sum(p1 * y)          (= tp)
                   sum(p1 + y)          (= 2*tp + fp + fn)
    dice  = (2*tp + smooth) / (sum(p1+y) + smooth),  clipped denominator min 1e-8
    loss_s = weight_ce * ce + weight_dice * (-dice)

backward, per element (K_i = (N - 2*y_i*(fp+fn)) / Dn^2 with N = 2*tp+smooth, Dn = sum(p1+y)+smooth):
    d/dx1 = w * [(p1 - y)/E + K_i * p0*p1]
    d/dx0 = w * [(p0 - (1-y))/E - K_i * p0*p1]
    d/db_c = sum over elements of the dx gradient (accumulated as partials)

Numerics: fp32 in-kernel math over fp16 logits (the compiled reference also runs log_softmax in
fp32), fp32 global sums with fixed reduction order, no atomics. Tier N1.
"""
import torch
import triton
import triton.language as tl

_BS = 1024  # elements (rows = (n, s) pairs) per tile


@triton.jit
def _loss_partial(x_ptr, t_ptr, b_ptr, part_ptr, R, E,
                  HAS_BIAS: tl.constexpr, BS: tl.constexpr):
    # x: flat fp16 [R, 2] (channels_last logits), t: int64 [R], rows = n*S + s flattened
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < R
    xbase = x_ptr + offs[:, None] * 2 + tl.arange(0, 2)[None, :]
    x = tl.load(xbase, mask=m[:, None], other=0.).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(b_ptr + tl.arange(0, 2)).to(tl.float32)
        x = x + b[None, :]
    t = tl.load(t_ptr + offs, mask=m, other=0)
    y = (t == 1).to(tl.float32)
    x0, x1 = tl.split(x)
    mx = tl.maximum(x0, x1)
    e0 = tl.exp(x0 - mx)
    e1 = tl.exp(x1 - mx)
    z = e0 + e1
    p0 = e0 / z
    p1 = e1 / z
    # log p_target, numerically stable
    logp_t = tl.where(y > 0.5, x1 - mx - tl.log(z), x0 - mx - tl.log(z))
    s_nll = -logp_t
    s_py = p1 * y
    s_pd = p1 + y
    tl.store(part_ptr + pid * 3 + 0, tl.sum(tl.where(m, s_nll, 0.), axis=0))
    tl.store(part_ptr + pid * 3 + 1, tl.sum(tl.where(m, s_py, 0.), axis=0))
    tl.store(part_ptr + pid * 3 + 2, tl.sum(tl.where(m, s_pd, 0.), axis=0))


@triton.jit
def _loss_bwd(x_ptr, t_ptr, b_ptr, part_ptr, dx_ptr, scal_ptr, R, E,
              HAS_BIAS: tl.constexpr, BS: tl.constexpr):
    # scal_ptr: [4] fp32 = [w, inv_dn, inv_dn2, n_num] (0-dim GPU tensors, no host sync)
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < R
    xbase = x_ptr + offs[:, None] * 2 + tl.arange(0, 2)[None, :]
    x = tl.load(xbase, mask=m[:, None], other=0.).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(b_ptr + tl.arange(0, 2)).to(tl.float32)
        x = x + b[None, :]
    t = tl.load(t_ptr + offs, mask=m, other=0)
    y = (t == 1).to(tl.float32)
    x0, x1 = tl.split(x)
    mx = tl.maximum(x0, x1)
    e0 = tl.exp(x0 - mx)
    e1 = tl.exp(x1 - mx)
    z = e0 + e1
    p0 = e0 / z
    p1 = e1 / z
    pp = p0 * p1
    w = tl.load(scal_ptr + 0)
    inv_dn = tl.load(scal_ptr + 1)
    inv_dn2 = tl.load(scal_ptr + 2)
    n_num = tl.load(scal_ptr + 3)
    # dL_dice/dp_i = (N - 2*y_i*Dn) / Dn^2
    K = n_num * inv_dn2 - 2.0 * y * inv_dn
    g1 = w * ((p1 - y) / E + K * pp)
    g0 = w * ((p0 - (1.0 - y)) / E - K * pp)
    g = tl.join(g0, g1)
    tl.store(dx_ptr + offs[:, None] * 2 + tl.arange(0, 2)[None, :],
             g.to(dx_ptr.dtype.element_ty), mask=m[:, None])
    # bias gradient partials: sum of g over this tile per channel
    gz = tl.where(m[:, None], g, 0.)
    g0z, g1z = tl.split(gz)
    tl.store(part_ptr + pid * 2 + 0, tl.sum(g0z, axis=0))
    tl.store(part_ptr + pid * 2 + 1, tl.sum(g1z, axis=0))


class _FusedDSCEDice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        # flattened tensor arguments so autograd sees the graph edges:
        # n scales -> n logits, n targets, n biases (or None), then the python weight list
        weights = args[-1]
        n = (len(args) - 1) // 3
        xs, ts, biases = list(args[:n]), list(args[n:2 * n]), list(args[2 * n:3 * n])
        parts, stats, finals = [], [], []
        total = xs[0].new_zeros((), dtype=torch.float32)
        smooth = 1e-5
        for i, (x, t) in enumerate(zip(xs, ts)):
            N, C = x.shape[0], x.shape[1]
            S = x.numel() // (N * C)
            R, E = N * S, N * S
            b = biases[i]
            n_tiles = triton.cdiv(R, _BS)
            part = torch.empty((n_tiles, 3), dtype=torch.float32, device=x.device)
            _loss_partial[(n_tiles,)](x, t, x if b is None else b, part, R, E,
                                      HAS_BIAS=b is not None, BS=_BS, num_warps=4)
            psum = part.sum(0)
            ce = psum[0] / E
            tp, dn = psum[1], psum[2]
            dnc = torch.clamp(dn + smooth, 1e-8)
            dc = (2.0 * tp + smooth) / dnc
            total = total + weights[i] * (ce - dc)
            parts.append(part)
            stats.append((ce, tp, dn, dnc, E))
        ctx.save_for_backward(*xs, *[t for t in ts], *[b for b in biases if b is not None])
        ctx.xs, ctx.biases = xs, biases
        ctx.ts = ts
        ctx.weights = weights
        ctx.stats = stats
        return total

    @staticmethod
    def backward(ctx, g):
        xs, ts, biases, weights = ctx.xs, ctx.ts, ctx.biases, ctx.weights
        stats = ctx.stats
        gval = g.reshape(()) if g.dim() else g
        smooth = 1e-5
        gxs, gbs = [], []
        for i, x in enumerate(xs):
            ce, tp, dn, dnc, E = stats[i]
            N, C = x.shape[0], x.shape[1]
            S = x.numel() // (N * C)
            R = N * S
            b = biases[i]
            t = ts[i]
            if t.dim() == 5 and t.shape[1] == 1:
                t = t.contiguous().view(N, S)
            scal = torch.stack((weights[i] * gval, 1.0 / dnc, 1.0 / (dnc * dnc),
                                2.0 * tp + smooth)).contiguous()
            n_tiles = triton.cdiv(R, _BS)
            part = torch.empty((n_tiles, 2), dtype=torch.float32, device=x.device)
            dx = torch.empty_like(x)
            _loss_bwd[(n_tiles,)](x, t, x if b is None else b, part, dx, scal, R, E,
                                  HAS_BIAS=b is not None, BS=_BS, num_warps=4)
            gxs.append(dx)
            gbs.append(part.sum(0) if b is not None else None)
        return tuple(gxs) + (None,) * len(ts) + tuple(gbs) + (None,)


class FusedDSCEDiceLoss(torch.nn.Module):
    """Drop-in for the deep-supervision DC_and_CE chain (2 classes, no ignore label)."""

    def __init__(self, weights):
        super().__init__()
        self.weights = list(float(w) for w in weights)

    def forward(self, output, target):
        # output: list of logits (full resolution first), target: matching list
        active = [i for i, w in enumerate(self.weights) if w != 0.0]
        xs = [output[i] for i in active]
        ts = [target[i].contiguous() for i in active]
        biases = [getattr(self, f'_bias_{i}', None) for i in active]
        return _FusedDSCEDice.apply(*xs, *ts, *biases, [self.weights[i] for i in active])
