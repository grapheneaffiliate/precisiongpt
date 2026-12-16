"""Recheck the integer part and objective intervals with Python's exact integers.

This checks the proof transcript after the moment and logit interval step.
Use certify.sh to regenerate those enclosures from the supplied numerical panel.
"""

import json
import sys
from decimal import Decimal
from fractions import Fraction as R
from pathlib import Path


def verify(file="results/certificate.json"):
    data = json.loads(Path(file).read_text(), parse_float=Decimal)
    assert data["status"] == "PASS" and data["certified_masks"] == 1 << 24
    denom = 1 << data["coefficient_exponent"]
    h = data["full_lower"]
    assert len(h) == 24 and all(len(row) == len(h) for row in h)
    assert h == [list(s) for s in zip(*h)]
    forced = []
    for j in range(24):
        rest = [i for i in range(24) if i != j]
        order = sorted(rest, key=lambda i: -sum(abs(h[i][k]) for k in rest))
        value = h[j][j] + sum(
            min(0, h[i][i] + 2 * h[i][j] + sum(min(0, 2 * h[i][b]) for b in order[a + 1 :]))
            for a, i in enumerate(order)
        )
        assert value == data["conditional_integer_floors"][j]
        if value > 0:
            forced.append(j)
    assert forced == data["removed"]
    f = [i for i in range(24) if i not in forced]
    a = data["reduced_lower"]
    assert len(f) == len(a) == 19 and a == [list(s) for s in zip(*a)]
    finalists = {int(k): [R(x) for x in vals] for k, vals in data["finalist_deltas"].items()}
    winner = data["winner"]
    assert len(finalists) == 3 and all(l <= h for l, h in finalists.values())
    assert all(0 <= m < 1 << 24 and all(not (m & (1 << j)) for j in forced) for m in finalists)
    # A recursive independent enumeration carries the exact marginal cost of
    # setting each remaining bit. No floating comparisons are used here.
    seen = 0
    minimum = None
    min_mask = None

    def visit(n, m, s, c):
        nonlocal seen, minimum, min_mask
        if n == len(f):
            if m in finalists:
                return
            seen += 1
            if minimum is None or minimum > s:
                minimum, min_mask = s, m
            return
        visit(n + 1, m, s, c[1:])
        visit(
            n + 1,
            m + (1 << f[n]),
            s + c[0],
            [x + 2 * y for x, y in zip(c[1:], a[n][n + 1 :], strict=True)],
        )

    visit(0, 0, 0, [row[j] for j, row in enumerate(a)])
    assert seen == data["remaining_count"] - 3 and minimum == data["other_floor_integer"]
    runner = min(
        R(minimum, denom), R(0), *(low for m, (low, hi) in finalists.items() if m != winner)
    )
    gap = runner - finalists[winner][1]
    assert gap > 0
    return dict(
        unique_minimum=winner,
        proof_integer_bits=data["coefficient_exponent"],
        total_masks=1 << 24,
        forbidden_count=(1 << 24) - seen - 3,
        other_floor_count=seen,
        finalists=len(finalists),
        separation_lower_from_printed_intervals=float(gap),
        checked="All quadratic comparisons and the rounded-out objective intervals. Recompute inputs with certify.sh.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    print(json.dumps(verify(*sys.argv[1:]), indent=2))
