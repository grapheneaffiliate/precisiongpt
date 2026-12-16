"""Exhaustive falsification on small tables plus a 24-bit exact rational witness."""

import collections
import json
from fractions import Fraction as R
from pathlib import Path

import numpy as np

from mask_solver import branch, logsm, screen, solve


def rational():
    # Nonconstant Walsh characters on 5 bits are orthonormal under uniform q.
    k = 24
    v = 32
    E = [[(-1) ** ((j & i).bit_count()) for i in range(1, k + 1)] for j in range(v)]
    assert all(sum(row[i] for row in E) == 0 for i in range(k))
    assert all(
        sum(row[i] * row[j] for row in E) == int(i == j) * v for i in range(k) for j in range(k)
    )
    p = [R(1 + R(sum(row), 128), v) for row in E]
    assert min(p) > 0 and sum(p) == 1
    g = [sum((R(1, v) - p[j]) * R(E[j][i], 8) for j in range(v)) for i in range(k)]
    assert g == [-R(1, 1024)] * k
    # Every centered shift is at least -3. Its second moment is |y|/64.
    # exp(z) >= 1+z+z^2/(2+3) gives E exp >= 1+|y|/320.
    # log(1+v) >= 2v/(2+24/320), hence the positive bound below.
    curvature = 2 * R(1, 320) / (2 + R(k, 320))
    residual = curvature + g[0]
    assert curvature == R(1, 332) and residual > 0
    qlog = np.zeros((1, v))
    target = np.log(np.array([p], dtype=float))
    delta = np.array(E).T[:, None, :] / 8
    s = solve(target, qlog, delta)
    assert s["complete"] and s["flips"] == 0
    return dict(
        changes=k,
        categories=v,
        gradient_each=str(g[0]),
        lower_per_flip=str(residual),
        states=2**k,
        suboptimal=2**k - 1,
        exact_conclusion="Empty mask is uniquely optimal by the rational moment inequality.",
        numerical_search=dict(
            evaluated=s["evaluated"], pruned=s["pruned"], min_eigenvalue=s["lambda_min"]
        ),
    )


def brute():
    rng = np.random.default_rng(73109)
    stats = collections.Counter()
    worst = 0
    for i in range(210):
        k = 1 + i % 10
        n, m = int(rng.integers(1, 6)), int(rng.integers(2, 18))
        a = rng.normal(size=(n, m)) * rng.uniform(0.01, 6)
        b = a + rng.normal(size=a.shape) * rng.uniform(0.001, 3)
        d = rng.normal(size=(k, n, m)) * 10 ** rng.uniform(-4, 1)
        if i % 7 == 0:
            d[0] *= 0
        if i % 5 == 0 and k > 1:
            d[-1] = -d[0]
        if i % 3 == 0:
            d += rng.normal(size=(k, n, 1)) * 4
        if i % 19 == 0:
            b = a
        v = solve(a, b, d)
        bits = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(float)
        logits = b[None] + (bits @ d.reshape(k, -1)).reshape(-1, n, m)
        lp = logsm(a)
        loss = (np.exp(lp)[None] * (lp[None] - logsm(logits))).sum(-1).mean(-1)
        quad = ((bits @ np.array(v["bound_matrix"])) * bits).sum(1)
        excess = np.max(quad - loss + loss[0])
        worst = max(float(excess), worst)
        assert (
            excess < 2e-12
            and v["complete"]
            and abs(loss.min() - v["upper"]) < 2e-12
            and abs(loss[v["flips"]] - v["upper"]) < 2e-12
        )
        refin = screen(a, b, d)
        assert refin["complete"] and abs(loss.min() - refin["upper"]) < 2e-12
        assert abs(loss[refin["flips"]] - loss.min()) < 2e-12
        for step in refin["steps"]:
            for j, lower in zip(step["free"], step["floor"], strict=True):
                fixed = list(set(range(k)) - set(step["free"]))
                mask = (bits[:, j] == 1) & (bits[:, fixed].sum(1) == 0)
                assert lower <= loss[mask].min() - loss[0] + 2e-12
        stats.update(refined_evaluated=refin["evaluated"], refined_pruned=refin["pruned"])
        # Deliberately stop early. A stopped search may only return a bracket.
        cut = branch(v["bound_matrix"], lambda n: loss[n] - loss[0], max_nodes=6, max_evals=3)
        assert cut["lower_delta"] - 2e-12 <= loss.min() - loss[0] <= cut["upper_delta"] + 2e-12
        stats.update(
            tables=1,
            all_masks=1 << k,
            pruned=v["pruned"],
            evaluated=v["evaluated"],
            early_limits=int(not cut["complete"]),
        )
    return {**stats, "max_roundoff_bound_excess": worst}


if __name__ == "__main__":
    d = {"walsh": rational(), "random": brute()}
    print(json.dumps(d, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path("results/mask_check.json").write_text(json.dumps(d, indent=2) + "\n")
