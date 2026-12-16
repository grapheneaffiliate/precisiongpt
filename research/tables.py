"""Build tied vocabulary actions and score each through the complete teacher network."""

import csv
import time

import numpy as np

import model as M
from artifact import TABLE, table_bytes
from calibrate import CAL, FORMATS, D, stats
from heads import TableFactory, adjusted

RANKS = (1, 4, 8, 12, 16, 24, 32, 48)
VOCAB_FORMATS = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")
METHODS = ("pca", "post", "coord", "oblique")


def menu(W, C):
    yield "fp32", W
    for name in VOCAB_FORMATS:
        b = FORMATS[name]
        yield name + "/plain/0", M.Packed.make(b, W)
        f = TableFactory(W, b, True)
        A, B = f.bases(C, "coord", 0)
        yield name + "/center/0", f.make(A, B)
        for method in METHODS:
            mode = "pca" if method == "post" else method
            A, B = f.bases(C, mode, max(RANKS))
            for r in RANKS:
                yield (
                    f"{name}/{method}/{r}",
                    f.make(A[:, :r], B[:, :r], post=method in ("post", "post-oblique")),
                )
        del f


class Vocabulary:
    def __init__(self, w, st):
        self.W = w[TABLE]
        self.C = st["head_moment"]
        self.key = None

    def get(self, code):
        if code == "fp32":
            return self.W
        fmt, method, rr = code.split("/")
        b = FORMATS[fmt]
        if method == "plain":
            return M.Packed.make(b, self.W)
        if self.key != fmt:
            if self.key is not None:
                del self.f
            self.key = fmt
            self.f = TableFactory(self.W, b, True)
            self.ax = {}
        mode = {"post": "pca", "post-oblique": "oblique", "center": "coord"}.get(method, method)
        if mode not in self.ax:
            self.ax[mode] = self.f.bases(self.C, mode, max(RANKS))
        A, B = self.ax[mode]
        r = int(rr)
        if r not in (0, *RANKS):
            raise ValueError("Unsupported rank")
        return self.f.make(A[:, :r], B[:, :r], post=method in ("post", "post-oblique"))


def measure():
    w = M.reference()
    st = stats(w)
    ids, _, ix = M.panels("validation", *CAL)
    sel = slice(7, None, 8)
    p = M.run(ids, w, sel).double().log_softmax(-1)
    pp = p.exp()
    tic = time.perf_counter()
    with (D / "table_calibration.csv").open("w") as f:
        csvw = csv.writer(f)
        csvw.writerow(["unit", "format", "bytes", *ix])
        for i, (a, table) in enumerate(menu(w[TABLE], st["head_moment"])):
            vals = M.run(ids, adjusted(w, table), sel)
            v = (pp * (p - vals.double().log_softmax(-1))).sum(-1).mean(-1).numpy()
            assert np.isfinite(v).all() and v.min() >= -1.0e-10
            if a == "fp32":
                assert abs(v).max() < 1.0e-12
            size = table_bytes(table)
            csvw.writerow([TABLE, a, size, *v])
            f.flush()
            print(
                i,
                a,
                size,
                round(float(v.mean()), 8),
                round(time.perf_counter() - tic, 2),
                flush=True,
            )


if __name__ == "__main__":
    measure()
