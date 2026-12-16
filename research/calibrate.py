"""Training-free statistics and exact packed projection interventions.
All data come from the development (validation) split. No task labels are used.
"""

import csv
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F

import model as M
from heads import covariance

D = Path("results")
CACHE = Path("runtime")
D.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)
LAYERS = tuple(M.PROJ)
FORMATS = {"Q3_K": 3, "Q4_K": 14, "Q5_K": 15, "Q6_K": 6, "Q8_0": 8, "Q4_0": 4, "Q5_0": 5}
BODY = ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0")
FIT = (64, 512)
CAL = (16, 704)


def stats(w, reuse=True):
    path = CACHE / "fit.npz"
    if path.is_file() and reuse:
        z = np.load(path, allow_pickle=False)
        return {k: t.from_numpy(z[k]) for k in z.files}
    ids, _, ix = M.panels("validation", *FIT)
    s = {}

    def collect(k, x):
        d = x.flatten(0, 1).double().square().mean(0)
        s[k] = s.get(k, 0) + d

    hidden = []
    for inp in ids.split(4):
        h = M.start(inp, w)
        for j in range(12):
            h = M.block(h, w, j, observer=collect)
        hidden.append(F.layer_norm(h, (768,), w["ln_f.weight"], w["ln_f.bias"], 1e-5))
    s = {k: (v / v.mean()).clamp_min(1e-8).float() for k, v in s.items()}
    s["head_moment"] = covariance(t.cat(hidden), ridge=1e-4)
    s["ids"] = t.tensor(ix)
    np.savez(path, **{k: v.numpy() for k, v in s.items()})
    return s


def make_bank(w, st, fmt, weighted=True, reuse=True):
    """Cache is private to this run. Store all body bytes in the original order."""
    b = FORMATS[fmt]
    weighted = weighted and fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K")
    path = CACHE / (fmt + ("_imp.bin" if weighted else "_std.bin"))
    if path.exists() and reuse:
        a = {}
        with path.open("rb") as f:
            for k in LAYERS:
                m, n = w[k].shape
                size = M.lib.bytes_per_row(b, n) * m
                buf = np.fromfile(f, dtype=np.uint8, count=size)
                a[k] = M.Packed(b, m, n, t.from_numpy(buf))
            assert not f.read(1)
        return a
    start = time.perf_counter()
    a = {}
    with path.with_suffix(".part").open("wb") as f:
        for k in LAYERS:
            a[k] = M.Packed.make(b, w[k], st[k] if weighted else None)
            a[k].buf.numpy().tofile(f)
    path.with_suffix(".part").replace(path)
    print("encoded", fmt, weighted, round(time.perf_counter() - start, 2), flush=True)
    return a


def cache_hidden(w, x):
    h = M.start(x, w)
    states = []
    for j in range(12):
        states.append(h)
        h = M.block(h, w, j)
    states.append(h)
    return states


def finish_change(w, states, j, select):
    h = states[j]
    for i in range(j, 12):
        h = M.block(h, w, i)
    return M.finish(h, w, select)


def build_ledger():
    w = M.reference()
    st = stats(w)
    print("fit", len(st["ids"]), "windows", flush=True)
    ids, _, ix = M.panels("validation", *CAL)
    assert not (set(ix) & set(st["ids"].tolist()))
    tic = time.perf_counter()
    # One batch of windows, 8 positions/window. Same causal computation at every layer.
    states = cache_hidden(w, ids)
    select = slice(7, None, 8)
    z = M.finish(states[-1], w, select)
    p = z.double().log_softmax(-1)
    pp = p.exp()
    assert z.shape[:2] == (CAL[0], 8)
    rows = []
    for fmt in BODY:
        bank = make_bank(w, st, fmt)
        for i, k in enumerate(LAYERS):
            s = {**w, k: bank[k]}
            out = finish_change(s, states, i // 4, select)
            vals = (pp * (p - out.double().log_softmax(-1))).sum(-1).mean(-1).numpy()
            assert np.isfinite(vals).all() and vals.min() >= 0
            rows.append([k, fmt, bank[k].buf.numel(), *vals])
            if i % 12 == 11:
                print(fmt, i + 1, "elapsed", round(time.perf_counter() - tic, 2), flush=True)
        with (D / "body_calibration.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["unit", "format", "bytes", *ix])
            writer.writerows(rows)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    build_ledger()
