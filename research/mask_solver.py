"""Certify or search binary changes to additive logits.

Required inputs are dense NumPy arrays of shape [examples, categories] for
teacher and anchor logits, and [changes, examples, categories] for changes.
A single bit always denotes a flip away from the supplied anchor. This is
a certificate for the supplied affine logits on a fixed panel. Floating
calculations use a guard band but are not formal interval arithmetic.
"""

from __future__ import annotations

import math
import time

import numpy as np


def logsm(x):
    x = np.asarray(x, dtype=np.float64)
    a = x - x.max(axis=-1, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))


def information(t, b):
    return float((np.exp(t) * (t - b)).sum(axis=-1).mean())


def lower_matrix(target, anchor, delta):
    """The binary KL difference is >= y^T H y, in real arithmetic.

    target and anchor here must be normalized log probabilities. For each
    example form mean-centered logit displacements c and let L be the sum
    of negative parts at each class. The rational bounds used are
        exp(u) >= 1+u+u^2/(2+L)    for u >= -L, L >= 0,
        log(1+t) >= 2t/(2+U)       for 0 <= t <= U.
    This costs O(examples * categories * changes^2), once per anchor.
    """
    k, n, m = delta.shape
    g = np.zeros(k)
    H = np.zeros((k, k))
    for j in range(n):
        q = np.exp(anchor[j])
        p = np.exp(target[j])
        d = np.asarray(delta[:, j], dtype=np.float64, order="C")
        c = d - (d @ q)[:, None]
        g += d @ (q - p)
        L = -np.minimum(c, 0).sum(0)
        M = (c * (q / (2 + L))) @ c.T
        M = (M + M.T) * 0.5
        U = np.maximum(M, 0.0).sum()
        H += M * (2 / (2 + U))
    H += np.diag(g)
    return H / n, g / n


def branch(H, eval_mask, *, max_evals=1024, max_nodes=2_000_000, tol=2e-12):
    """Search with a quadratic lower bound at zero, one candidate per bit vector.

    eval_mask returns the true objective DIFFERENCE from the anchor. The input
    H has already absorbed the linear cost on its diagonal. Includes the anchor
    when counting evaluations. A limit always returns the unresolved count
    and a lower bound. No rejection with a loose floating-point comparison.
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or not 1 <= len(H) <= 128:
        raise ValueError("Need a 1..128 dimensional square bound")
    if not np.isfinite(H).all() or not np.allclose(H, H.T, rtol=0, atol=1e-10):
        raise ValueError("Bad symmetric Hessian bound")
    if max_evals < 1 or max_nodes < 1 or not 0 <= tol < 1:
        raise ValueError("Invalid limits or tolerance")
    k = len(H)
    H = (H + H.T) * 0.5
    relabel = np.argsort(-np.abs(H).sum(1), kind="stable")
    Q = H[relabel, :][:, relabel]
    interactions = np.triu(2 * Q, 1)
    negative = np.minimum(interactions, 0).sum(1)
    incumbent = 0.0
    chosen = 0
    nodes = 0
    scored = 1
    omitted = 0
    open_count = 0
    provisional = math.inf

    def visit(depth, prefix, constant, linear):
        nonlocal incumbent, chosen, nodes, scored, omitted, provisional, open_count
        nodes += 1
        multiplicity = 1 << (k - depth)
        # Each future pair term Tij yi yj >= min(0,Tij) yi.
        lb = constant + float(np.minimum(linear + negative[depth:], 0).sum())
        # The zero vector's objective has already been evaluated.
        to_count = multiplicity - int(prefix == 0)
        if not to_count:
            return
        if lb > incumbent + tol:
            omitted += to_count
            return
        if nodes >= max_nodes or scored >= max_evals:
            open_count += to_count
            provisional = min(provisional, lb)
            return
        if depth == k:
            # The bitset is in the original block order.
            loss = float(eval_mask(prefix))
            scored += 1
            if not math.isfinite(loss) or loss < lb - tol:
                raise ArithmeticError(("Bound failed", loss, lb, prefix))
            if (loss, prefix) < (incumbent, chosen):
                incumbent, chosen = loss, prefix
            return
        mark = 1 << int(relabel[depth])

        def left():
            visit(depth + 1, prefix, constant, linear[1:])

        def right():
            visit(
                depth + 1,
                prefix | mark,
                constant + linear[0],
                linear[1:] + interactions[depth, depth + 1 :],
            )

        if linear[0] < 0:
            right()
            left()
        else:
            left()
            right()

    visit(0, 0, 0.0, np.diag(Q))
    assert omitted + scored + open_count == 1 << k
    return dict(
        flips=chosen,
        lower_delta=min(float(provisional), incumbent),
        upper_delta=incumbent,
        remaining=open_count,
        pruned=omitted,
        evaluated=scored,
        states=1 << k,
        nodes=nodes,
        complete=open_count == 0,
        tolerance=tol,
    )


def solve(teacher, anchor, delta, **limits):
    """Minimize mean teacher-forward KL in nats for all binary schedules."""
    start = time.perf_counter()
    t = np.asarray(teacher)
    b = np.asarray(anchor)
    d = np.asarray(delta)
    if (
        t.ndim != 2
        or b.shape != t.shape
        or d.ndim != 3
        or d.shape[1:] != b.shape
        or min(t.shape) < 1
    ):
        raise ValueError("Expected [examples,categories] and [changes,examples,categories]")
    if not all(
        np.issubdtype(a.dtype, np.number) and np.isfinite(a).all() and np.isrealobj(a)
        for a in [t, b, d]
    ):
        raise ValueError("Need real, finite logits")
    t = logsm(t)
    b = logsm(b)
    f0 = information(t, b)
    H, g = lower_matrix(t, b, d)

    def score(bitset):
        v = b.copy()
        while bitset:
            low = bitset & (-bitset)
            v += d[low.bit_length() - 1]
            bitset ^= low
        return information(t, logsm(v)) - f0

    tm = time.perf_counter()
    r = branch(H, score, **limits)
    r.update(
        anchor=f0,
        upper=f0 + r["upper_delta"],
        lower=max(0.0, f0 + r["lower_delta"]),
        flip_indexes=[j for j in range(len(d)) if (r["flips"] >> j) & 1],
        gradient=g.tolist(),
        lambda_min=float(np.linalg.eigvalsh(H)[0]),
        bound_seconds=tm - start,
        search_seconds=time.perf_counter() - tm,
        bound_matrix=H.tolist(),
    )
    return r


def conditional_floor(H, j):
    """Lower bound on y^T H y with y[j]=1, for a symmetric k by k array."""
    rest = np.delete(np.arange(len(H)), j)
    sub = H[np.ix_(rest, rest)]
    order = np.argsort(-np.abs(sub).sum(1), kind="stable")
    rows = sub[order, :][:, order]
    future = np.minimum(2 * np.triu(rows, 1), 0).sum(1)
    return float(
        H[j, j] + np.minimum(rows.diagonal() + 2 * H[j, rest[order]] + future, 0).sum()
    )


def screen(teacher, anchor, delta, *, tol=2e-12, **limits):
    """Drop provably non-improving flips, then REBUILD the moment bound.

    The lower envelope of each remaining class tightens as flips are fixed.
    A lower bound above the reference excludes all schedules containing that
    flip. Refinement always leaves the reference feasible. This step does not
    evaluate any alternative softmax distributions.
    """
    start = time.perf_counter()
    t = logsm(teacher)
    b = logsm(anchor)
    d = np.asarray(delta)
    if (
        t.shape != b.shape
        or d.ndim != 3
        or d.shape[1:] != t.shape
        or not len(d)
        or not np.isfinite(t).all()
        or not np.isfinite(b).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Invalid dimensions or logits")
    keep = list(range(len(d)))
    steps = []
    while keep:
        h, g = lower_matrix(t, b, d if len(keep) == len(d) else d[keep])
        floors = [conditional_floor(h, j) for j in range(len(keep))]
        drop = [k for k, lb in zip(keep, floors) if lb > tol]
        steps.append(
            dict(
                free=keep.copy(),
                floor=floors,
                excluded=drop,
                global_gradient=g.tolist(),
                lower_matrix=h.tolist(),
            )
        )
        if not drop:
            break
        keep = [k for k in keep if k not in drop]
    f0 = information(t, b)

    def score(mask):
        v = b.copy()
        for j, k in enumerate(keep):
            if mask & (1 << j):
                v += d[k]
        return information(t, logsm(v)) - f0

    mid = time.perf_counter()
    if keep:
        r = branch(h, score, tol=tol, **limits)
        flips = [k for j, k in enumerate(keep) if r["flips"] & (1 << j)]
        r["flips"] = sum(1 << k for k in flips)
        r["flip_indexes"] = flips
    else:
        r = dict(
            flips=0,
            flip_indexes=[],
            evaluated=1,
            pruned=0,
            remaining=0,
            nodes=1,
            complete=True,
            tolerance=tol,
            lower_delta=0.0,
            upper_delta=0.0,
            states=1,
        )
    r["states"] = 1 << len(d)
    r["excluded_by_floors"] = r["states"] - (1 << len(keep))
    r["pruned"] += r["excluded_by_floors"]
    assert r["pruned"] + r["evaluated"] + r["remaining"] == r["states"]
    r.update(
        anchor=f0,
        upper=f0 + r["upper_delta"],
        lower=max(0.0, f0 + r["lower_delta"]),
        steps=steps,
        bound_seconds=mid - start,
        search_seconds=time.perf_counter() - mid,
    )
    return r
