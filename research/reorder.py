"""Rearrange a packed linear layer and an existing low-rank correction.

Needs PyTorch, not a training library. No custom operator is required by
this module. Supply your own observable packed operator with three functions:
Z(x) for the real runtime matmul, Z.lookup(index) for the unrounded reconstructed
rows, and Z.m and Z.k for shape. For an untied layer only the matmul is used
at inference. Treat the real kernel as a black box. All tensors are row-major.
"""

from __future__ import annotations

import torch as t


def fitted_lift(C, B):
    """Return the least-squares lift C B (B.T C B)^-1. C is a second moment."""
    if C.ndim != 2 or C.shape != (B.shape[0], B.shape[0]) or B.ndim != 2 or not B.shape[1]:
        raise ValueError("Bad moment or right factor")
    x = B.double()
    a = C.double() @ x
    m = x.T @ a
    if not t.allclose(C, C.T, rtol=1e-5, atol=1e-7) or not t.isfinite(m).all():
        raise ValueError("Need a finite symmetric moment")
    return t.cholesky_solve(a.T, t.linalg.cholesky((m + m.T) * 0.5)).T.to(B.dtype)


def mask_lift(A, block, flip_mask):
    """Zero the rows of the blocks to be left as post corrections."""
    d = A.shape[0]
    if block <= 0 or d % block or not 0 <= flip_mask < 1 << (d // block):
        raise ValueError("Invalid block selection")
    a = A.clone()
    for i in range(d // block):
        if flip_mask & (1 << i):
            a[i * block : (i + 1) * block] = 0
    return a.contiguous()


class Reordered:
    def __init__(self, Z, L, B, D, mean=None):
        if (
            B.ndim != 2
            or B.shape != L.shape
            or D.shape != (Z.m, B.shape[1])
            or B.shape[0] != Z.k
        ):
            raise ValueError("Check left/right factor shapes")
        if mean is not None and mean.shape != (Z.k,):
            raise ValueError("Wrong mean dimension")
        factors = (L, B, D) if mean is None else (L, B, D, mean)
        if not all(
            t.isfinite(s).all()
            and s.is_floating_point()
            and s.device == L.device
            and s.dtype == L.dtype
            for s in factors
        ):
            raise ValueError("Expect finite, compatible floating factors")
        self.Z, self.L, self.B, self.D, self.mean = (
            Z,
            L.contiguous(),
            B.contiguous(),
            D.contiguous(),
            mean,
        )

    def __call__(self, x):
        c = x @ self.B
        return self.Z(x - c @ self.L.T) + c @ self.D.T

    def lookup(self, index):
        z = self.Z.lookup(index)
        correction = (self.D[index] - z @ self.L) @ self.B.T
        return z + correction if self.mean is None else z + correction + self.mean


@t.no_grad()
def compile_layer(Z, U, B, L, mean=None, chunk=2048):
    """Start with nominal Z + U B^T and compile to Z(x-Lc)+(U+ZL)c.

    Select L by measurement. L=0 is the original post path and can win.
    Only dequantize chunks offline. Never use Z(L.T) for ZL, because that
    would introduce a second activation rounding into the stored correction.
    """
    if (
        chunk <= 0
        or B.ndim != 2
        or U.shape != (Z.m, B.shape[1])
        or B.shape != L.shape
        or L.shape[0] != Z.k
    ):
        raise ValueError("Check the number of rows and columns")
    D = t.empty_like(U)
    for a in range(0, Z.m, chunk):
        end = min(a + chunk, Z.m)
        z = Z.lookup(t.arange(a, end, device=L.device, dtype=t.long))
        D[a:end] = (U[a:end].double() + z.double() @ L.double()).to(U.dtype)
    return Reordered(Z, L, B, D, mean)
