"""CPU checks for the standalone adapter. Requires only torch."""

import json
from pathlib import Path

import torch as t

from reorder import compile_layer, fitted_lift, mask_lift


class RowTable:
    def __init__(self, base, step):
        self.base = base
        self.m, self.k = base.shape
        self.step = step

    def quantized(self, x):
        return (x / self.step).round() * self.step if self.step else x

    def lookup(self, idx):
        return self.base[idx]

    def __call__(self, x):
        return self.quantized(x) @ self.base.T


def test():
    t.manual_seed(73)
    t.set_num_threads(1)
    worst = 0
    tested = 0
    for dtype in [t.float64, t.float32]:
        for d, v, r in [(8, 21, 3), (12, 28, 1), (20, 17, 4)]:
            h = t.randn((100, d), dtype=dtype)
            C = h.T @ h / len(h)
            z = t.randn(v, d, dtype=dtype)
            B = t.linalg.qr(t.randn(d, r, dtype=dtype))[0]
            U = t.randn(v, r, dtype=dtype)
            L = fitted_lift(C, B)
            assert t.allclose(B.T @ L, t.eye(r, dtype=dtype), atol=1e-5, rtol=1e-5)
            mean = t.randn(d, dtype=dtype)
            target = z + U @ B.T
            refs = h @ target.T
            c = h @ B
            s = (h - c @ L.T).square().sum()
            for _ in range(4):
                A = t.randn_like(L)
                assert s <= (h - c @ A.T).square().sum() + 1e-5
            for mask in range(1 << (d // 4)):
                A = mask_lift(L, 4, mask)
                for step in [0, 0.125]:
                    p = RowTable(z, step)
                    module = compile_layer(p, U, B, A, mean, chunk=7)
                    delta = h - c @ A.T
                    expected = refs + (p.quantized(delta) - delta) @ z.T
                    err = float((expected - module(h)).abs().max())
                    err = max(
                        err, float((target + mean - module.lookup(t.arange(v))).abs().max())
                    )
                    assert err < (3e-5 if dtype == t.float32 else 1e-12)
                    tested += 1
                    worst = max(worst, err)
    out = dict(cases=tested, max_abs=worst)
    print(json.dumps(out))
    Path("results").mkdir(exist_ok=True)
    Path("results/reorder_checks.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    test()
