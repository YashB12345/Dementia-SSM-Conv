"""
Parallel selective scan for MedMamba on MPS/CPU.

The macOS `mamba-ssm-macos` port runs the selective scan as a Python loop over
tokens (3136 steps at MedMamba's first stage), which makes MedMamba unusably
slow on Apple Silicon. This module computes the same recurrence with a
Hillis-Steele parallel scan (log2(L) vectorised steps) and a custom backward,
copied from ReadADNIMAC/MambaVesselNet_cls/model_mvn/mamba_parallel.py.

`selective_scan_fn` matches the mamba_ssm call signature MedMamba uses, including
grouped B/C (MedMamba's 4 scan directions, B/C shaped (b, K, N, L)).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _linear_scan(a, b):
    """h_t = a_t * h_{t-1} + b_t along dim 1 with h_{-1} = 0. Returns h. Consumes (overwrites) a and b."""
    L = a.shape[1]
    k = 1
    while k < L:
        # right-hand sides are computed from the old values before being written back
        b[:, k:] = b[:, k:] + a[:, k:] * b[:, :-k]
        a[:, k:] = a[:, k:] * a[:, :-k]
        k *= 2
    return b


class _SelectiveScan(torch.autograd.Function):
    """
    u, delta: (B, L, D)   A: (D, N)   Bm, Cm: (B, L, N)   Dskip: (D,)
    y_t = sum_n h_t[:, n] * C_t[n] + D * u_t,  with h from the recurrence above.
    """

    @staticmethod
    def forward(ctx, u, delta, A, Bm, Cm, Dskip):
        dA = torch.exp(delta.unsqueeze(-1) * A)                         # (B, L, D, N)
        dBu = (delta * u).unsqueeze(-1) * Bm.unsqueeze(2)               # (B, L, D, N)
        h = _linear_scan(dA, dBu)                                       # dA is consumed here
        y = torch.einsum("bldn,bln->bld", h, Cm) + u * Dskip
        ctx.save_for_backward(u, delta, A, Bm, Cm, Dskip, h)
        return y

    @staticmethod
    def backward(ctx, gy):
        u, delta, A, Bm, Cm, Dskip, h = ctx.saved_tensors
        gy = gy.contiguous()
        dA = torch.exp(delta.unsqueeze(-1) * A)                         # recompute (cheap)

        gC = torch.einsum("bld,bldn->bln", gy, h)
        gh = gy.unsqueeze(-1) * Cm.unsqueeze(2)                         # dL/dh_t from y_t only

        # adjoint recurrence, run backwards in time: g_t = gh_t + dA_{t+1} * g_{t+1}
        a_next = torch.zeros_like(dA)
        a_next[:, :-1] = dA[:, 1:]
        g = _linear_scan(a_next.flip(1), gh.flip(1)).flip(1)            # total dL/dh_t

        h_prev = torch.zeros_like(h)
        h_prev[:, 1:] = h[:, :-1]
        g_logdA = g * h_prev * dA                                       # dL/d(delta*A)
        del h_prev, a_next, dA

        gB_u = torch.einsum("bldn,bln->bld", g, Bm)                     # sum_n g * B
        gdelta = torch.einsum("bldn,dn->bld", g_logdA, A) + gB_u * u
        gA = torch.einsum("bldn,bld->dn", g_logdA, delta)
        gB = torch.einsum("bldn,bld->bln", g, delta * u)
        gu = gB_u * delta + gy * Dskip
        gD = (gy * u).sum((0, 1))
        return gu, gdelta, gA, gB, gC, gD


def selective_scan(u, delta, A, Bm, Cm, Dskip):
    dtype = u.dtype
    y = _SelectiveScan.apply(u.float(), delta.float(), A.float(), Bm.float(), Cm.float(), Dskip.float())
    return y.to(dtype)


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    """Drop-in for mamba_ssm.ops.selective_scan_interface.selective_scan_fn.

    u, delta: (b, G*d, L)   A: (G*d, N)   B, C: (b, G, N, L) or (b, N, L)   D: (G*d,)
    Returns (b, G*d, L) in float32.
    """
    if return_last_state:
        raise NotImplementedError("return_last_state is not supported (MedMamba does not use it)")
    u, delta, A = u.float(), delta.float(), A.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    if B.dim() == 3:                      # ungrouped: one B/C for all channels
        B, C = B[:, None], C[:, None]
    G = B.shape[1]
    d = u.shape[1] // G
    if D is None:
        D = u.new_zeros(u.shape[1])
    ys = []
    for g in range(G):                    # one parallel scan per scan direction
        sl = slice(g * d, (g + 1) * d)
        y = _SelectiveScan.apply(u[:, sl].transpose(1, 2), delta[:, sl].transpose(1, 2), A[sl],
                                 B[:, g].float().transpose(1, 2), C[:, g].float().transpose(1, 2),
                                 D[sl].float())
        ys.append(y.transpose(1, 2))
    out = torch.cat(ys, dim=1)
    if z is not None:
        out = out * F.silu(z.float())
    return out
