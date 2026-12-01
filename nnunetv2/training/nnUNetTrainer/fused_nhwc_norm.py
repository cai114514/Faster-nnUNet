"""
Fused NHWC (channels_last_3d) building blocks for the nnU-Net 3D fullres U-Net.

Why: under AMP fp16, cuDNN's implicit-GEMM engines (fprop/dgrad/wgrad), the transposed convs and
torch.cat all take NHWC activations natively, but stock NCDHW activations pay a pair of
nchw<->nhwc layout kernels per conv (~27% of GPU kernel time on A800/Dataset009_Spleen
3d_fullres), eager InstanceNorm3d is slow and forces contiguous() on channels_last inputs, and
eager torch.cat along the channel dim of channels_last tensors falls back to strided copies at
~3% of memory bandwidth. This module replaces the glue between convolutions:

- ``FusedNHWCInstanceNormLeakyReLU``: InstanceNorm3d(affine) + LeakyReLU fused into three Triton
  kernels (fwd) / four (bwd). Input may be NCDHW or channels_last_3d, output is channels_last_3d.
  All statistics and accumulation in fp32, fixed reduction order, no atomics (deterministic).
- ``fast_cat``: concat along the channel dim of two channels_last_3d tensors as one Triton kernel
  (fwd + bwd), coalesced along the channel axis.
- ``NHWCConvNormReLU``: conv (no bias) + fused norm. A conv bias feeding an InstanceNorm is
  mathematically inert: a per-channel shift cancels exactly in (x - mean)/std, so the bias is
  simply not added. Reference grads for those biases are numerical noise of the reference's fp16
  add; they are left as None here (the optimizer skips them, exactly like the dead deep
  supervision head). The segmentation layers keep their biases: nothing normalises them.

Numerics tier: N1 - identical math, different reduction/rounding order (fp32 stats, fp16 in/out).
"""
from typing import Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BC = 32          # channels per tile (BC=64 degrades the cross-thread reduction layout)
_BS_RED = 1024    # spatial rows per tile in the reduction kernels (stats / bwd partial)
_BS_PNT = 32      # spatial rows per tile in the pointwise kernels


def _bc_for(C: int) -> int:
    return _BC


# ---------------------------------------------------------------- stats kernels (forward)

@triton.jit
def _stats_partial(x_ptr, sum_ptr, sq_ptr, N, C, S, sn, sc, ss,
                   BC: tl.constexpr, BS: tl.constexpr, C_: tl.constexpr, CL_IN: tl.constexpr):
    pid = tl.program_id(0)
    n_st = tl.cdiv(S, BS)
    n_ct = tl.cdiv(C, BC)
    n = pid // (n_ct * n_st)
    rem = pid % (n_ct * n_st)
    ct = rem // n_st
    st = rem % n_st
    offs_c = ct * BC + tl.arange(0, BC)
    offs_s = st * BS + tl.arange(0, BS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = smask[:, None] & cmask[None, :]
    if CL_IN:
        ptrs = x_ptr + n * (S * C_) + offs_s[:, None] * C_ + offs_c[None, :]
    else:
        ptrs = x_ptr + n * sn + offs_s[:, None] * ss + offs_c[None, :] * sc
    x = tl.load(ptrs, mask=mask, other=0.).to(tl.float32)
    ssum = tl.sum(x, axis=0)
    ssq = tl.sum(x * x, axis=0)
    tl.store(sum_ptr + (n * n_st + st) * C + offs_c, ssum, mask=cmask)
    tl.store(sq_ptr + (n * n_st + st) * C + offs_c, ssq, mask=cmask)


@triton.jit
def _normalize_lrelu(x_ptr, mean_ptr, rstd_ptr, gamma_ptr, beta_ptr, y_ptr,
                     N, C, S, sn, sc, ss, sxn, sxc, sxs, slope,
                     BC: tl.constexpr, BS: tl.constexpr, C_: tl.constexpr,
                     CL_IN: tl.constexpr, CL_OUT: tl.constexpr):
    pid = tl.program_id(0)
    n_st = tl.cdiv(S, BS)
    n_ct = tl.cdiv(C, BC)
    n = pid // (n_ct * n_st)
    rem = pid % (n_ct * n_st)
    ct = rem // n_st
    st = rem % n_st
    offs_c = ct * BC + tl.arange(0, BC)
    offs_s = st * BS + tl.arange(0, BS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = smask[:, None] & cmask[None, :]
    mean = tl.load(mean_ptr + n * C + offs_c, mask=cmask, other=0.)
    rstd = tl.load(rstd_ptr + n * C + offs_c, mask=cmask, other=0.)
    gamma = tl.load(gamma_ptr + offs_c, mask=cmask, other=0.)
    beta = tl.load(beta_ptr + offs_c, mask=cmask, other=0.)
    if CL_IN:
        xptr = x_ptr + n * (S * C_) + offs_s[:, None] * C_ + offs_c[None, :]
    else:
        xptr = x_ptr + n * sn + offs_s[:, None] * ss + offs_c[None, :] * sc
    if CL_OUT:
        yptr = y_ptr + n * (S * C_) + offs_s[:, None] * C_ + offs_c[None, :]
    else:
        yptr = y_ptr + n * sxn + offs_s[:, None] * sxs + offs_c[None, :] * sxc
    x = tl.load(xptr, mask=mask, other=0.).to(tl.float32)
    xhat = (x - mean[None, :]) * rstd[None, :]
    y = xhat * gamma[None, :] + beta[None, :]
    y = tl.where(y > 0.0, y, y * slope)
    tl.store(yptr, y.to(y_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- backward kernels

@triton.jit
def _bwd_partial(x_ptr, g_ptr, mean_ptr, rstd_ptr, gamma_ptr, beta_ptr,
                 pg_ptr, N, C, S, sn, sc, ss, gsn, gsc, gss, slope,
                 BC: tl.constexpr, BS: tl.constexpr, C_: tl.constexpr, CL_IN: tl.constexpr):
    pid = tl.program_id(0)
    n_st = tl.cdiv(S, BS)
    n_ct = tl.cdiv(C, BC)
    n = pid // (n_ct * n_st)
    rem = pid % (n_ct * n_st)
    ct = rem // n_st
    st = rem % n_st
    offs_c = ct * BC + tl.arange(0, BC)
    offs_s = st * BS + tl.arange(0, BS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = smask[:, None] & cmask[None, :]
    mean = tl.load(mean_ptr + n * C + offs_c, mask=cmask, other=0.)
    rstd = tl.load(rstd_ptr + n * C + offs_c, mask=cmask, other=0.)
    gamma = tl.load(gamma_ptr + offs_c, mask=cmask, other=0.)
    beta = tl.load(beta_ptr + offs_c, mask=cmask, other=0.)
    if CL_IN:
        xptr = x_ptr + n * (S * C_) + offs_s[:, None] * C_ + offs_c[None, :]
    else:
        xptr = x_ptr + n * sn + offs_s[:, None] * ss + offs_c[None, :] * sc
    gptr = g_ptr + n * gsn + offs_s[:, None] * gss + offs_c[None, :] * gsc
    x = tl.load(xptr, mask=mask, other=0.).to(tl.float32)
    g = tl.load(gptr, mask=mask, other=0.).to(tl.float32)
    xhat = (x - mean[None, :]) * rstd[None, :]
    pre = xhat * gamma[None, :] + beta[None, :]
    g_eff = tl.where(pre > 0.0, g, g * slope)
    pg = tl.sum(g_eff, axis=0)
    pgx = tl.sum(g_eff * xhat, axis=0)
    base = (n * n_st + st) * (2 * C_)
    tl.store(pg_ptr + base + offs_c, pg, mask=cmask)
    tl.store(pg_ptr + base + C_ + offs_c, pgx, mask=cmask)


@triton.jit
def _bwd_grad_input(x_ptr, g_ptr, mean_ptr, rstd_ptr, gamma_ptr, beta_ptr,
                    mean_g_ptr, mean_gx_ptr, dx_ptr,
                    N, C, S, sn, sc, ss, gsn, gsc, gss, dxn, dxc, dxs, slope,
                    BC: tl.constexpr, BS: tl.constexpr, C_: tl.constexpr,
                    CL_IN: tl.constexpr, CL_OUT: tl.constexpr):
    pid = tl.program_id(0)
    n_st = tl.cdiv(S, BS)
    n_ct = tl.cdiv(C, BC)
    n = pid // (n_ct * n_st)
    rem = pid % (n_ct * n_st)
    ct = rem // n_st
    st = rem % n_st
    offs_c = ct * BC + tl.arange(0, BC)
    offs_s = st * BS + tl.arange(0, BS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = smask[:, None] & cmask[None, :]
    mean = tl.load(mean_ptr + n * C + offs_c, mask=cmask, other=0.)
    rstd = tl.load(rstd_ptr + n * C + offs_c, mask=cmask, other=0.)
    gamma = tl.load(gamma_ptr + offs_c, mask=cmask, other=0.)
    beta = tl.load(beta_ptr + offs_c, mask=cmask, other=0.)
    mean_g = tl.load(mean_g_ptr + n * C + offs_c, mask=cmask, other=0.)
    mean_gx = tl.load(mean_gx_ptr + n * C + offs_c, mask=cmask, other=0.)
    xptr = x_ptr + n * sn + offs_s[:, None] * ss + offs_c[None, :] * sc
    gptr = g_ptr + n * gsn + offs_s[:, None] * gss + offs_c[None, :] * gsc
    if CL_OUT:
        dxptr = dx_ptr + n * (S * C_) + offs_s[:, None] * C_ + offs_c[None, :]
    else:
        dxptr = dx_ptr + n * dxn + offs_s[:, None] * dxs + offs_c[None, :] * dxc
    x = tl.load(xptr, mask=mask, other=0.).to(tl.float32)
    g = tl.load(gptr, mask=mask, other=0.).to(tl.float32)
    xhat = (x - mean[None, :]) * rstd[None, :]
    pre = xhat * gamma[None, :] + beta[None, :]
    g_eff = tl.where(pre > 0.0, g, g * slope)
    dx = (gamma * rstd)[None, :] * (g_eff - mean_g[None, :] - xhat * mean_gx[None, :])
    tl.store(dxptr, dx.to(dx_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- concat kernel

@triton.jit
def _cat_fwd(a_ptr, b_ptr, out_ptr, R, CA: tl.constexpr, CB: tl.constexpr, C: tl.constexpr,
             BC: tl.constexpr, BS: tl.constexpr):
    # grid: rows x (c-tiles of part A + c-tiles of part B); each program touches exactly one
    # source tensor with a uniform mask so loads and stores vectorize fully.
    # flat NHWC addressing: element [r, c] at r * C_src + c
    pid = tl.program_id(0)
    n_ct_a = tl.cdiv(CA, BC)
    n_ct_b = tl.cdiv(CB, BC)
    n_ct = n_ct_a + n_ct_b
    n_rt = tl.cdiv(R, BS)
    rb = pid % n_rt
    part_tile = pid // n_rt
    offs_r = rb * BS + tl.arange(0, BS)
    rmask = offs_r < R
    if part_tile < n_ct_a:
        offs_c = part_tile * BC + tl.arange(0, BC)
        cmask = offs_c < CA
        m = rmask[:, None] & cmask[None, :]
        v = tl.load(a_ptr + offs_r[:, None] * CA + offs_c[None, :], mask=m, other=0.)
        tl.store(out_ptr + offs_r[:, None] * C + offs_c[None, :], v, mask=m)
    else:
        ct = part_tile - n_ct_a
        offs_c = ct * BC + tl.arange(0, BC)
        cmask = offs_c < CB
        m = rmask[:, None] & cmask[None, :]
        v = tl.load(b_ptr + offs_r[:, None] * CB + offs_c[None, :], mask=m, other=0.)
        tl.store(out_ptr + offs_r[:, None] * C + (CA + offs_c)[None, :], v, mask=m)


@triton.jit
def _cat_bwd(g_ptr, ga_ptr, gb_ptr, R, CA: tl.constexpr, CB: tl.constexpr, C: tl.constexpr,
             BC: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    n_ct_a = tl.cdiv(CA, BC)
    n_ct_b = tl.cdiv(CB, BC)
    n_ct = n_ct_a + n_ct_b
    n_rt = tl.cdiv(R, BS)
    rb = pid % n_rt
    part_tile = pid // n_rt
    offs_r = rb * BS + tl.arange(0, BS)
    rmask = offs_r < R
    if part_tile < n_ct_a:
        offs_c = part_tile * BC + tl.arange(0, BC)
        cmask = offs_c < CA
        m = rmask[:, None] & cmask[None, :]
        v = tl.load(g_ptr + offs_r[:, None] * C + offs_c[None, :], mask=m, other=0.)
        tl.store(ga_ptr + offs_r[:, None] * CA + offs_c[None, :], v, mask=m)
    else:
        ct = part_tile - n_ct_a
        offs_c = ct * BC + tl.arange(0, BC)
        cmask = offs_c < CB
        m = rmask[:, None] & cmask[None, :]
        v = tl.load(g_ptr + offs_r[:, None] * C + (CA + offs_c)[None, :], mask=m, other=0.)
        tl.store(gb_ptr + offs_r[:, None] * CB + offs_c[None, :], v, mask=m)


class _FastCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        N, CA, S = a.shape[0], a.shape[1], a.numel() // (a.shape[0] * a.shape[1])
        CB = b.shape[1]
        C = CA + CB
        R = N * S
        assert a.is_contiguous(memory_format=torch.channels_last_3d) and \
            b.is_contiguous(memory_format=torch.channels_last_3d), 'fast_cat needs channels_last_3d inputs'
        out = torch.empty((N, C, *a.shape[2:]), dtype=a.dtype, device=a.device,
                          memory_format=torch.channels_last_3d)
        _cat_bc = 64 if C % 64 == 0 else 32
        grid = (triton.cdiv(R, 128) * (triton.cdiv(CA, _cat_bc) + triton.cdiv(CB, _cat_bc)),)
        _cat_fwd[grid](a, b, out, R, CA=CA, CB=CB, C=C, BC=_cat_bc, BS=128, num_warps=4)
        ctx.CA, ctx.CB, ctx.C, ctx.R = CA, CB, C, R
        return out

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        CA, CB, C, R = ctx.CA, ctx.CB, ctx.C, ctx.R
        if not g.is_contiguous(memory_format=torch.channels_last_3d):
            g = g.contiguous(memory_format=torch.channels_last_3d)
        N = g.shape[0]
        spatial = tuple(g.shape[2:])
        ga = torch.empty((N, CA, *spatial), dtype=g.dtype, device=g.device,
                         memory_format=torch.channels_last_3d)
        gb = torch.empty((N, CB, *spatial), dtype=g.dtype, device=g.device,
                         memory_format=torch.channels_last_3d)
        _cat_bc = 64 if C % 64 == 0 else 32
        grid = (triton.cdiv(R, 128) * (triton.cdiv(CA, _cat_bc) + triton.cdiv(CB, _cat_bc)),)
        _cat_bwd[grid](g, ga, gb, R, CA=CA, CB=CB, C=C, BC=_cat_bc, BS=128, num_warps=4)
        return ga, gb


def fast_cat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.cat((a, b), dim=1) for channels_last_3d tensors of equal spatial shape."""
    return _FastCat.apply(a, b)


# ---------------------------------------------------------------- fused norm autograd




@triton.jit
def _fwd_finalize(sum_ptr, sq_ptr, mean_ptr, rstd_ptr, C, S, n_st, eps,
                  BC: tl.constexpr, RED: tl.constexpr):
    # grid: (N * n_ct). One program reduces the partials of one (n, c-tile) and writes
    # mean / rstd directly, replacing ~10 small eager ops per norm.
    pid = tl.program_id(0)
    n_ct = tl.cdiv(C, BC)
    n = pid // n_ct
    ct = pid % n_ct
    offs_c = ct * BC + tl.arange(0, BC)
    cmask = offs_c < C
    acc = tl.zeros([BC], tl.float32)
    acc2 = tl.zeros([BC], tl.float32)
    for i in range(0, n_st, RED):
        idx = i + tl.arange(0, RED)
        m = (idx < n_st)[:, None] & cmask[None, :]
        v = tl.load(sum_ptr + (n * n_st + idx[:, None]) * C + offs_c[None, :], mask=m, other=0.)
        acc += tl.sum(v, axis=0)
        v2 = tl.load(sq_ptr + (n * n_st + idx[:, None]) * C + offs_c[None, :], mask=m, other=0.)
        acc2 += tl.sum(v2, axis=0)
    mean = acc / S
    var = acc2 / S - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + n * C + offs_c, mean, mask=cmask)
    tl.store(rstd_ptr + n * C + offs_c, rstd, mask=cmask)


@triton.jit
def _bwd_finalize2(pg_ptr, mean_g_ptr, mean_gx_ptr, dgamma_ptr, dbeta_ptr, C, S, n_st, N,
                   BC: tl.constexpr, RED: tl.constexpr):
    # grid: ((N + 1) * n_ct). Programs 0..N*n_ct-1 write mean_g / mean_gx rows; the last row of
    # programs additionally reduces over all n for dgamma / dbeta (the partials are small and
    # L2-resident, so the redundant pass is cheap).
    pid = tl.program_id(0)
    n_ct = tl.cdiv(C, BC)
    which = pid // n_ct
    ct = pid % n_ct
    offs_c = ct * BC + tl.arange(0, BC)
    cmask = offs_c < C
    if which < N:
        acc = tl.zeros([BC], tl.float32)
        acc2 = tl.zeros([BC], tl.float32)
        for i in range(0, n_st, RED):
            idx = i + tl.arange(0, RED)
            m = (idx < n_st)[:, None] & cmask[None, :]
            base = (which * n_st + idx[:, None]) * (2 * C)
            v = tl.load(pg_ptr + base + offs_c[None, :], mask=m, other=0.)
            acc += tl.sum(v, axis=0)
            v2 = tl.load(pg_ptr + base + C + offs_c[None, :], mask=m, other=0.)
            acc2 += tl.sum(v2, axis=0)
        tl.store(mean_g_ptr + which * C + offs_c, acc / S, mask=cmask)
        tl.store(mean_gx_ptr + which * C + offs_c, acc2 / S, mask=cmask)
    else:
        accg = tl.zeros([BC], tl.float32)
        accgb = tl.zeros([BC], tl.float32)
        for nn in range(0, N):
            a = tl.zeros([BC], tl.float32)
            a2 = tl.zeros([BC], tl.float32)
            for i in range(0, n_st, RED):
                idx = i + tl.arange(0, RED)
                m = (idx < n_st)[:, None] & cmask[None, :]
                base = (nn * n_st + idx[:, None]) * (2 * C)
                v = tl.load(pg_ptr + base + offs_c[None, :], mask=m, other=0.)
                a += tl.sum(v, axis=0)
                v2 = tl.load(pg_ptr + base + C + offs_c[None, :], mask=m, other=0.)
                a2 += tl.sum(v2, axis=0)
            accg += a
            accgb += a2
        tl.store(dgamma_ptr + offs_c, accgb, mask=cmask)
        tl.store(dbeta_ptr + offs_c, accg, mask=cmask)


class _FusedNHWCInstanceNormLeakyReLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                eps: float, slope: float):
        N, C = x.shape[0], x.shape[1]
        S = x.numel() // (N * C)
        # input may be NCDHW (first layer) or channels_last_3d; output is always channels_last_3d.
        # (n, c, s) addressing works for both layouts: stride(4) is the merged-s stride in either.
        sn, sc, ss = x.stride(0), x.stride(1), x.stride(4)
        osn, osc, oss = S * C, 1, C
        cl_in = sc == 1
        bc = _bc_for(C)
        n_st = triton.cdiv(S, _BS_RED)
        n_ct = triton.cdiv(C, bc)
        grid1 = (N * n_ct * n_st,)
        sum_p = torch.empty((N, n_st, C), dtype=torch.float32, device=x.device)
        sq_p = torch.empty((N, n_st, C), dtype=torch.float32, device=x.device)
        _stats_partial[grid1](x, sum_p, sq_p, N, C, S, sn, sc, ss,
                              BC=bc, BS=_BS_RED, C_=C, CL_IN=cl_in, num_warps=8)
        mean = torch.empty((N, C), dtype=torch.float32, device=x.device)
        rstd = torch.empty((N, C), dtype=torch.float32, device=x.device)
        _fwd_finalize[(N * n_ct,)](sum_p, sq_p, mean, rstd, C, S, n_st, eps,
                                   BC=bc, RED=128, num_warps=4)
        y = torch.empty_like(x, memory_format=torch.channels_last_3d)
        n_st_p = triton.cdiv(S, _BS_PNT)
        grid_p = (N * n_ct * n_st_p,)
        _normalize_lrelu[grid_p](x, mean, rstd, gamma, beta, y,
                                 N, C, S, sn, sc, ss, osn, osc, oss, slope,
                                 BC=bc, BS=_BS_PNT, C_=C, CL_IN=cl_in, CL_OUT=True, num_warps=4)
        ctx.save_for_backward(x, gamma, beta, mean, rstd)
        ctx.x_strides = (sn, sc, ss)
        ctx.eps, ctx.slope, ctx.S, ctx.n_st = eps, slope, S, n_st
        return y

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        x, gamma, beta, mean, rstd = ctx.saved_tensors
        sn, sc, ss = ctx.x_strides
        N, C = x.shape[0], x.shape[1]
        S = ctx.S
        n_st = ctx.n_st
        slope = ctx.slope
        if not g.is_contiguous(memory_format=torch.channels_last_3d):
            g = g.contiguous(memory_format=torch.channels_last_3d)
        gsn, gsc, gss = g.stride(0), g.stride(1), g.stride(4)
        osn, osc, oss = S * C, 1, C
        bc = _bc_for(C)
        n_ct = triton.cdiv(C, bc)
        grid1 = (N * n_ct * n_st,)
        pg2 = torch.empty((N, n_st, 2, C), dtype=torch.float32, device=x.device)
        cl_in = sc == 1
        _bwd_partial[grid1](x, g, mean, rstd, gamma, beta, pg2,
                            N, C, S, sn, sc, ss, gsn, gsc, gss, slope,
                            BC=bc, BS=_BS_RED, C_=C, CL_IN=cl_in, num_warps=8)
        mean_g = torch.empty((N, C), dtype=torch.float32, device=x.device)
        mean_gx = torch.empty((N, C), dtype=torch.float32, device=x.device)
        dgamma = torch.empty((C,), dtype=torch.float32, device=x.device)
        dbeta = torch.empty((C,), dtype=torch.float32, device=x.device)
        _bwd_finalize2[((N + 1) * n_ct,)](pg2, mean_g, mean_gx, dgamma, dbeta, C, S, n_st, N,
                                          BC=bc, RED=128, num_warps=4)
        # the gradient of x keeps x's layout: the first (NCDHW) norm feeds the stem conv whose
        # wgrad wants an NCDHW grad_output (a channels_last one costs a 4.7 ms strided copy)
        dx = torch.empty_like(x)
        dxn, dxc, dxs = dx.stride(0), dx.stride(1), dx.stride(4)
        n_st_p = triton.cdiv(S, _BS_PNT)
        grid_p = (N * n_ct * n_st_p,)
        dx_cl = dx.stride(1) == 1
        _bwd_grad_input[grid_p](x, g, mean, rstd, gamma, beta, mean_g, mean_gx, dx,
                                N, C, S, sn, sc, ss, gsn, gsc, gss, dxn, dxc, dxs, slope,
                                BC=bc, BS=_BS_PNT, C_=C, CL_IN=cl_in, CL_OUT=dx_cl, num_warps=4)
        return dx, dgamma, dbeta, None, None


class FusedNHWCInstanceNormLeakyReLU(torch.nn.Module):
    """
    Drop-in replacement for the ConvDropoutNormReLU sequence
    InstanceNorm3d(num_features, affine=True) followed by LeakyReLU(slope, inplace=True).
    """

    def __init__(self, num_features: int, eps: float = 1e-5, slope: float = 0.01):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(num_features))
        self.bias = torch.nn.Parameter(torch.zeros(num_features))
        self.eps = eps
        self.slope = slope

    @classmethod
    def from_modules(cls, norm: torch.nn.Module, nonlin: torch.nn.Module) -> 'FusedNHWCInstanceNormLeakyReLU':
        m = cls(norm.num_features, norm.eps, nonlin.negative_slope)
        # the network is already on its device when the swap happens
        m = m.to(device=norm.weight.device, dtype=norm.weight.dtype)
        with torch.no_grad():
            m.weight.copy_(norm.weight)
            m.bias.copy_(norm.bias)
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FusedNHWCInstanceNormLeakyReLU.apply(x, self.weight, self.bias, self.eps, self.slope)


class NHWCConvNormReLU(torch.nn.Module):
    """
    Replacement for ConvDropoutNormReLU (conv -> InstanceNorm -> LeakyReLU, nonlin_first=False):
    conv runs without its bias (a per-channel shift cancels exactly in the following instance
    norm; see module docstring) and the norm+activation are the fused Triton kernels above.
    The original conv module keeps its parameters (the optimizer sees the same tensors); its
    bias simply never receives a gradient, like the dead deep supervision head.
    """

    def __init__(self, conv: torch.nn.Conv3d, fused_norm: 'FusedNHWCInstanceNormLeakyReLU',
                 use_w16: bool = False):
        super().__init__()
        self.conv = conv
        self.norm = fused_norm
        # optional fp16 shadow weight (leaf): reproduces exactly what autocast does per call
        # (cast fp32->fp16 in the forward, fp16 grad cast back to fp32 for the master weight),
        # but the cast happens once per step instead of once per conv call. Managed by
        # nnUNetTrainer.train_step (refresh after optimizer step, grad conversion after backward).
        self.use_w16 = use_w16
        self.w16 = None
        # A C==1 input is layout-ambiguous, so ATen always routes the conv through the NCDHW
        # path (a ~0.8 ms/iter pair of layout kernels for the full-resolution output). Zero-
        # padding the input to two channels removes the ambiguity - a channels_last_3d C==2
        # tensor plus the original (NCDHW) weight takes the NHWC path directly. The zero channel
        # contributes exactly nothing: the padded weight column is a constant zero block and its
        # gradient is dropped by the cat backward.
        self._pad_channel = conv.in_channels == 1 and conv.groups == 1
        if self._pad_channel:
            self._zero_w = torch.zeros((conv.out_channels, 1, *conv.kernel_size),
                                        dtype=conv.weight.dtype, device=conv.weight.device)

    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        spatial = tuple(x.shape[2:])
        xp = torch.empty((N, 2, *spatial), dtype=x.dtype, device=x.device,
                         memory_format=torch.channels_last_3d)
        xp.zero_()
        xp[:, 0:1].copy_(x)
        return xp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_channel:
            x = self._pad_input(x)
            w = torch.cat([self.conv.weight, self._zero_w], dim=1)
        elif self.use_w16:
            if self.w16 is None:
                self.w16 = self.conv.weight.detach().to(torch.float16).requires_grad_(True)
            w = self.w16
        else:
            w = self.conv.weight
        z = F.conv3d(x, w, None, self.conv.stride, self.conv.padding,
                     self.conv.dilation, self.conv.groups)
        return self.norm(z)


class NHWCDecoder(torch.nn.Module):
    """
    Wrapper around the PlainConvUNet UNetDecoder that keeps the original submodules (so
    parameters, checkpoint paths and the optimizer see the same objects) but runs the forward
    with channels_last_3d-friendly ops: the transposed convs run without their bias (inert in
    front of the following instance norms, see module docstring) and the skip concatenation uses
    the Triton cat kernel instead of torch.cat (which degrades to strided copies on
    channels_last tensors).
    """

    def __init__(self, decoder: torch.nn.Module, use_w16: bool = False):
        super().__init__()
        # expose the submodules at the same attribute paths the original decoder used, so
        # parameter names (checkpoints, grad records) are unchanged
        self.transpconvs = decoder.transpconvs
        self.stages = decoder.stages
        self.seg_layers = decoder.seg_layers
        self.deep_supervision = decoder.deep_supervision
        self.use_w16 = use_w16
        self.tc_w16 = [None] * len(self.transpconvs)
        self.sl_w16 = [None] * len(self.seg_layers)

    def _tc_w(self, i):
        if not self.use_w16:
            return self.transpconvs[i].weight
        if self.tc_w16[i] is None:
            self.tc_w16[i] = self.transpconvs[i].weight.detach().to(torch.float16).requires_grad_(True)
        return self.tc_w16[i]

    def _sl_w(self, i):
        if not self.use_w16:
            return self.seg_layers[i].weight
        if self.sl_w16[i] is None:
            self.sl_w16[i] = self.seg_layers[i].weight.detach().to(torch.float16).requires_grad_(True)
        return self.sl_w16[i]

    def forward(self, skips):
        dec = self
        lres_input = skips[-1]
        seg_outputs = []
        for s in range(len(dec.stages)):
            tc = dec.transpconvs[s]
            x = F.conv_transpose3d(lres_input, dec._tc_w(s), None, tc.stride, tc.padding,
                                   tc.output_padding, tc.groups, tc.dilation)
            x = fast_cat(x, skips[-(s + 2)])
            x = dec.stages[s](x)
            if dec.deep_supervision:
                sl = dec.seg_layers[s]
                # bias-free: train_step's channels_last->NCDHW transpose adds it in the same pass
                seg_outputs.append(F.conv3d(x, dec._sl_w(s), None, sl.stride, sl.padding,
                                            sl.dilation, sl.groups))
            elif s == (len(dec.stages) - 1):
                sl = dec.seg_layers[-1]
                seg_outputs.append(F.conv3d(x, dec._sl_w(-1), None, sl.stride, sl.padding,
                                            sl.dilation, sl.groups))
            lres_input = x
        return seg_outputs[::-1]


# ---------------------------------------------------------------- layout transpose

@triton.jit
def _cl_to_nchw(x_ptr, out_ptr, bias_ptr, N, C, S,
                BCS: tl.constexpr, BCC: tl.constexpr, HAS_BIAS: tl.constexpr):
    # in: channels_last_3d  (n, c, s) at (n * S + s) * C + c
    # out: NCDHW contiguous (n, c, s) at (n * C + c) * S + s
    pid = tl.program_id(0)
    n_s = tl.cdiv(S, BCS)
    n_c = tl.cdiv(C, BCC)
    n = pid // (n_c * n_s)
    rem = pid % (n_c * n_s)
    cc = rem // n_s
    sc = rem % n_s
    offs_c = cc * BCC + tl.arange(0, BCC)
    offs_s = sc * BCS + tl.arange(0, BCS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = cmask[:, None] & smask[None, :]
    src = x_ptr + (n * S + offs_s[None, :]) * C + offs_c[:, None]
    v = tl.load(src, mask=mask, other=0.).to(tl.float32)
    if HAS_BIAS:
        v += tl.load(bias_ptr + offs_c, mask=cmask, other=0.)[:, None]
    dst = out_ptr + (n * C + offs_c[:, None]) * S + offs_s[None, :]
    tl.store(dst, v.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _nchw_to_cl(x_ptr, out_ptr, N, C, S,
                BCS: tl.constexpr, BCC: tl.constexpr):
    # in: NCDHW contiguous (n, c, s) at (n * C + c) * S + s
    # out: channels_last_3d (n, c, s) at (n * S + s) * C + c
    pid = tl.program_id(0)
    n_s = tl.cdiv(S, BCS)
    n_c = tl.cdiv(C, BCC)
    n = pid // (n_c * n_s)
    rem = pid % (n_c * n_s)
    cc = rem // n_s
    sc = rem % n_s
    offs_c = cc * BCC + tl.arange(0, BCC)
    offs_s = sc * BCS + tl.arange(0, BCS)
    cmask = offs_c < C
    smask = offs_s < S
    mask = cmask[:, None] & smask[None, :]
    src = x_ptr + (n * C + offs_c[:, None]) * S + offs_s[None, :]
    v = tl.load(src, mask=mask, other=0.)
    dst = out_ptr + (n * S + offs_s[None, :]) * C + offs_c[:, None]
    tl.store(dst, v, mask=mask)


def _launch_cl_to_nchw(x: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    N, C = x.shape[0], x.shape[1]
    S = x.numel() // (N * C)
    out = torch.empty((N, C, *x.shape[2:]), dtype=x.dtype, device=x.device)
    bcs, bcc = 64, 64
    if C % 64 != 0:
        bcc = 32
    grid = (N * triton.cdiv(C, bcc) * triton.cdiv(S, bcs),)
    if bias is None:
        _cl_to_nchw[grid](x, out, x, N, C, S, BCS=bcs, BCC=bcc, HAS_BIAS=False, num_warps=4)
    else:
        _cl_to_nchw[grid](x, out, bias, N, C, S, BCS=bcs, BCC=bcc, HAS_BIAS=True, num_warps=4)
    return out


def _launch_nchw_to_cl(x: torch.Tensor) -> torch.Tensor:
    N, C = x.shape[0], x.shape[1]
    S = x.numel() // (N * C)
    out = torch.empty((N, C, *x.shape[2:]), dtype=x.dtype, device=x.device,
                      memory_format=torch.channels_last_3d)
    bcs, bcc = 64, 64
    if C % 64 != 0:
        bcc = 32
    grid = (N * triton.cdiv(C, bcc) * triton.cdiv(S, bcs),)
    _nchw_to_cl[grid](x, out, N, C, S, BCS=bcs, BCC=bcc, num_warps=4)
    return out


class _ClToNchw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
        ctx.has_bias = bias is not None
        return _launch_cl_to_nchw(x, bias)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        gx = _launch_nchw_to_cl(g if g.is_contiguous() else g.contiguous())
        if ctx.has_bias:
            gb = g.sum(tuple(range(0, g.dim()))) if g.dim() == 1 else g.sum((0, *range(2, g.dim())))
            return gx, gb
        return gx, None


def cl_to_nchw(x: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    """channels_last_3d [N, C, D, H, W] -> contiguous NCDHW copy (one coalesced Triton kernel),
    optionally adding a per-channel bias (the seg layer's) in the same pass."""
    return _ClToNchw.apply(x, bias)


def _iter_w16(network):
    """Yields (fp32 master param, fp16 shadow leaf) for every cached conv weight."""
    from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
    for mod in network.modules():
        if isinstance(mod, NHWCConvNormReLU) and mod.use_w16 and mod.w16 is not None:
            yield mod.conv.weight, mod.w16
        elif isinstance(mod, NHWCDecoder):
            for i in range(len(mod.transpconvs)):
                if mod.use_w16 and mod.tc_w16[i] is not None:
                    yield mod.transpconvs[i].weight, mod.tc_w16[i]
            for i in range(len(mod.seg_layers)):
                if mod.use_w16 and mod.sl_w16[i] is not None:
                    yield mod.seg_layers[i].weight, mod.sl_w16[i]


def refresh_w16(network) -> None:
    """After optimizer.step: copy the updated fp32 masters into the fp16 shadows (one kernel)."""
    pairs = list(_iter_w16(network))
    if pairs:
        with torch.no_grad():
            torch._foreach_copy_([w16 for _, w16 in pairs], [p for p, _ in pairs])


def collect_w16_grads(network, optimizer) -> None:
    """After backward: move each fp16 shadow's gradient into the master's .grad (fp32, NCDHW)."""
    pairs = list(_iter_w16(network))
    for p, w16 in pairs:
        if w16.grad is not None:
            p.grad = w16.grad.to(torch.float32)
            w16.grad = None
        elif p.grad is None:
            p.grad = torch.zeros_like(p)
