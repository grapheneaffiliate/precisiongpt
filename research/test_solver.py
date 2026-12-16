"""Exhaustive comparisons including missing points on the lower convex hull."""

import json
import tempfile
from itertools import product
from pathlib import Path
from random import Random

from optimizer import (
    SCALE,
    Choice,
    price_hull,
    prune_exact,
    read_ledger,
    solve,
    support_audit,
)


def tests():
    if not __debug__:
        raise RuntimeError("Run with assertions")
    x = Random(866750)
    cases = actions = unsupported = 0
    for n in range(1, 8):
        for rep in range(45):
            groups = {
                str(i): [
                    Choice(str(j), x.randint(0, 14), x.randint(-12, 50))
                    for j in range(x.randint(2, 4))
                ]
                for i in range(n)
            }
            fixed = x.randint(0, 21)
            vals = {}
            for a in product(*groups.values()):
                size = fixed + sum(v.size for v in a)
                val = (sum(v.loss for v in a), tuple(v.name for v in a))
                if size not in vals or val < vals[size]:
                    vals[size] = val
                actions += 1
            steps = prune_exact(vals)
            hull = set(price_hull(steps))
            for k in range(4):
                cap = x.randint(min(vals), max(vals))
                prior = [a for a in steps if a.size <= cap]
                out, states = solve(groups, cap, fixed)
                want = prior[-1]
                assert states == prior
                assert (out["bytes"], out["score_units"], tuple(out["choices"].values())) == (
                    want.size,
                    want.loss,
                    want.picks,
                )
                x2, _ = solve(groups, cap, fixed, tail=str(n - 1))
                assert (x2["bytes"], x2["score_units"], x2["choices"]) == (
                    out["bytes"],
                    out["score_units"],
                    out["choices"],
                )
                ok = support_audit(groups, fixed, out)["supported"]
                assert ok == (want in hull)
                unsupported += int(not ok)
                cases += 1
            try:
                solve(groups, min(vals) - 1, fixed)
            except ValueError:
                pass
            else:
                raise AssertionError("Infeasible target accepted")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sample.csv"
        header = "unit,format,bytes,1,2\n"
        for body in ("g,a,-12,0,0\n", "g,a,1,3,nan\n", "g,x,1,1,2\ng,x,2,1,1", "k,a,2,1"):
            f.write_text(header + body)
            try:
                read_ledger(f)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid CSV accepted")
        f.write_text(header + "g,x,7,5,7\n")
        assert read_ledger(f, 1)["g"][0].loss == 7 * SCALE
    group = {"demo": [Choice("small", 1, 10), Choice("middle", 2, 6), Choice("large", 3, 0)]}
    r, _ = solve(group, 2)
    assert r["choices"] == {"demo": "middle"} and not support_audit(group, 0, r)["supported"]
    return dict(
        hard_caps=cases,
        independent_tables=315,
        enumerated_assignments=actions,
        unsupported_cases=unsupported,
    )


if __name__ == "__main__":
    print(json.dumps(tests(), indent=2))
