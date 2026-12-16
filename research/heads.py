"""One packed vocabulary table with a subspace shared by lookup and output.

For a V by d source W, optional softmax shift mu, keep Z=GGML(W-mu).
A and B are d by r and B.T @ A is the identity. Save D=(W-mu)@A.
Use Z(I-A B.T) + D B.T in *both* directions. Dot kernels also quantize
the residual activations. Neither inference direction needs dense W.
"""

import torch as t
import torch.nn.functional as F

from model import Packed, block, start


class TiedTable:
    def __init__(self, Z, A, B, D, mu, post=False):
        if not isinstance(Z, Packed):
            raise TypeError("Need packed base table")
        self.Z = Z
        self.A, self.B, self.D, self.mu = [x.contiguous() for x in (A, B, D, mu)]
        r = A.shape[1]
        if not (A.shape == B.shape == (Z.k, r) and D.shape == (Z.m, r) and mu.shape == (Z.k,)):
            raise ValueError("Inconsistent table shapes")
        if not all(
            x.dtype == t.float32 and x.device.type == "cpu" and t.isfinite(x).all()
            for x in (A, B, D, mu)
        ):
            raise ValueError("Side factors must be finite CPU float32")
        if r and not t.allclose(B.T @ A, t.eye(r), atol=1e-4, rtol=1e-4):
            raise ValueError("Incorrect projection factors")
        self.r = r
        self.post = bool(post)

    def lookup(self, ids):
        z = self.Z.lookup(ids)
        if self.r:
            coefficients = F.embedding(ids, self.D)
            if not self.post:
                coefficients = coefficients - z @ self.A
            z = z + coefficients @ self.B.T
        return z + self.mu

    def __call__(self, h):
        if not self.r:
            return self.Z(h)
        c = h @ self.B
        return self.Z(h if self.post else h - c @ self.A.T) + F.linear(c, self.D)

    def side_bytes(self):
        return 4 * sum(v.numel() for v in [self.A, self.B, self.D, self.mu])

    def reconstruct(self, idx):
        """Rows of the explicit linear operator before rounding dot operands."""
        z = self.Z.lookup(idx)
        return z + (F.embedding(idx, self.D) - (0 if self.post else z @ self.A)) @ self.B.T


def features(ids, w):
    h = start(ids, w)
    for i in range(12):
        h = block(h, w, i)
    return F.layer_norm(h, (768,), w["ln_f.weight"], w["ln_f.bias"], 1e-5)


def covariance(x, ridge=0.0):
    y = x.flatten(0, -2).double()
    h = (y.T @ y) / len(y)
    return h + ridge * h.diagonal().mean() * t.eye(h.size(0), dtype=h.dtype)


def axes(C, E, method, r):
    """Basis computed in float64. E is a V by d error, C a d by d moment."""
    k = C.shape[0]
    if not 0 <= r <= k:
        raise ValueError("Invalid rank")
    if not r:
        return t.empty(k, 0), t.empty(k, 0)
    if method == "coord":
        U = t.eye(k)[:, C.diagonal().argsort(descending=True)[:r]]
        return U, U
    if method == "pca":
        U = t.linalg.eigh(C)[1].flip(1)[:, :r].float()
        return U, U
    if method != "oblique":
        raise ValueError(method)
    L = t.linalg.cholesky(C)
    ec = t.zeros(k, k, dtype=t.double)
    for tile in E.split(2048):
        v = tile.double()
        ec += v.T @ v
    pot = L.T @ ec @ L
    U = t.linalg.eigh(pot)[1].flip(1)[:, :r]
    A = L @ U
    B = t.linalg.solve_triangular(L.T, U, upper=True)
    # Invariant scaling balances norms of D, A and B.
    norm = A.norm(dim=0)
    return (A / norm).float(), (B * norm).float()


class TableFactory:
    def __init__(self, W, head_format, center=True):
        self.mu = W.mean(0) if center else t.zeros_like(W[0])
        self.Y = (W - self.mu).contiguous()
        self.Z = Packed.make(head_format, self.Y)
        self.E = self.Y - self.Z.dequant()

    def bases(self, C, method, r):
        return axes(C, self.E, method, r)

    def make(self, A, B, post=False):
        return TiedTable(self.Z, A, B, (self.E if post else self.Y) @ A, self.mu, post)


def adjusted(w, table):
    return {**w, "wte.weight": table}
