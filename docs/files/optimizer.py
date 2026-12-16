#!/usr/bin/env python3
"""Choose one supported format per unit under an exact integer byte budget.

Pure Python, no dependencies. Handles raw point estimates or columns of aligned
calibration losses. Keeps every nondominated rate, including unsupported points
that no scalar shadow price would return. Useful with layer groups of any size.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from fractions import Fraction
from math import prod
from pathlib import Path

SCALE = 10**12


@dataclass(frozen=True)
class Choice:
    name: str
    size: int
    loss: int


@dataclass(frozen=True)
class State:
    size: int
    loss: int
    picks: tuple


def dec(x):
    v = Decimal(str(x))
    if not v.is_finite():
        raise ValueError("need finite calibration values")
    return v


def as_units(x):
    return int((dec(x) * SCALE).to_integral_value(rounding=ROUND_HALF_EVEN))


def read_ledger(path, risk="0"):
    """Required columns unit,format,bytes followed by loss samples. Labels may
    identify rows/windows, but each numeric column must be in the same units.
    Negative values are permitted for changes relative to an anchor."""
    groups = {}
    seen = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as f, localcontext() as ctx:
        ctx.prec = 55
        reader = csv.reader(f)
        columns = next(reader, [])
        if (
            columns[:3] != ["unit", "format", "bytes"]
            or len(columns) < 4
            or len(set(columns)) != len(columns)
        ):
            raise ValueError(
                "Use unique headers unit,format,bytes followed by one or more loss columns"
            )
        t = dec(risk)
        if t < 0:
            raise ValueError("Risk must be nonnegative")
        for rownum, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError("Inconsistent row length at line " + str(rownum))
            k, a, n, *v = row
            if not k.strip() or not a.strip() or (k, a) in seen:
                raise ValueError("Missing or duplicate option at line " + str(rownum))
            seen.add((k, a))
            n = int(n)
            if n < 0:
                raise ValueError("Negative bytes at line " + str(rownum))
            v = [dec(u) for u in v]
            mu = sum(v) / len(v)
            if len(v) == 1 and t:
                raise ValueError("Risk penalty requires repeated measurements")
            se = (
                (sum((u - mu) ** 2 for u in v) / (len(v) * (len(v) - 1))).sqrt()
                if len(v) > 1
                else Decimal(0)
            )
            groups.setdefault(k, []).append(Choice(a, n, as_units(mu + t * se)))
    if not groups:
        raise ValueError("No choices supplied")
    return groups


def prune_exact(by_size):
    """Integer comparisons only. Each value is (loss, tuple of chosen names)."""
    best = None
    kept = []
    for n in sorted(by_size):
        v, c = by_size[n]
        if best is None or v < best:
            kept.append(State(n, v, c))
            best = v
    return kept


def affordable(states, n):
    i = bisect.bisect_right(states, n, key=lambda s: s.size)
    return states[i - 1] if i else None


def advance(states, options, limit):
    best = {}
    for option in options:
        for st in states:
            n = st.size + option.size
            if n > limit:
                break
            loss = st.loss + option.loss
            old = best.get(n)
            if old is not None and loss > old[0]:
                continue
            item = (loss, st.picks + (option.name,))
            if old is None or item < old:
                best[n] = item
    return prune_exact(best)


def price_hull(states):
    """Lower hull for loss + price*bytes. Never used for pruning the DP."""
    h = []
    for v in states:
        while len(h) > 1:
            a, b = h[-2], h[-1]
            if (b.loss - a.loss) * (v.size - b.size) <= (v.loss - b.loss) * (b.size - a.size):
                break
            h.pop()
        h.append(v)
    return h


def solve(groups, cap, fixed=0, tail=None, full_frontier=False):
    """Exact for the additive integer ledger and hard byte cap.

    A final unit with many distinct residual ranks can be evaluated against
    the body frontier by binary search. This avoids a large Cartesian product.
    full_frontier instead retains every strict improvement up to the cap.
    """
    t0 = time.perf_counter()
    if type(cap) is not int or type(fixed) is not int or cap < 0 or fixed < 0:
        raise ValueError("Byte counts must be nonnegative integers")
    if not groups or any(not opts for opts in groups.values()):
        raise ValueError("Empty unit")
    for k, opts in groups.items():
        if len({a.name for a in opts}) != len(opts):
            raise ValueError("Duplicate option")
        if any(type(a.size) is not int or a.size < 0 or type(a.loss) is not int for a in opts):
            raise ValueError("Options require integer bytes and integer loss units")
    names = list(groups)
    if tail is not None:
        if tail not in groups:
            raise ValueError("Unknown tail unit")
        names.remove(tail)
        names.append(tail)
    floor = fixed + sum(min(v.size for v in x) for x in groups.values())
    if cap < floor:
        raise ValueError(f"Cap infeasible. Smallest file requires {floor} bytes.")
    remaining = floor - fixed
    states = [State(fixed, 0, ())]
    widths = []
    for k in names:
        opts = groups[k]
        remaining -= min(v.size for v in opts)
        if k == tail and not full_frontier:
            hits = []
            for a in opts:
                st = affordable(states, cap - a.size)
                if st:
                    hits.append(State(st.size + a.size, st.loss + a.loss, st.picks + (a.name,)))
            states = [min(hits, key=lambda s: (s.loss, s.size, s.picks))]
        else:
            states = advance(states, opts, cap - remaining)
        widths.append(len(states))
    winner = states[-1]
    assignment = dict(zip(names, winner.picks, strict=True))
    verify = [next(v for v in groups[k] if v.name == assignment[k]) for k in names]
    if (
        sum(v.size for v in verify) + fixed != winner.size
        or winner.size > cap
        or sum(v.loss for v in verify) != winner.loss
    ):
        raise ArithmeticError("Independent bill failed")
    result = dict(
        bytes=winner.size,
        cap=cap,
        fixed=fixed,
        slack=cap - winner.size,
        minimum_file=floor,
        score_units=winner.loss,
        scale=SCALE,
        score=winner.loss / SCALE,
        choices=assignment,
        cartesian_maps=str(prod(len(v) for v in groups.values())),
        largest_retained_frontier=max(widths),
        solve_seconds=time.perf_counter() - t0,
        scope="Exact on supplied rounded additive scores and byte counts. Validate the assembled model.",
    )
    return result, states


def support_audit(groups, fixed, winner):
    """A global shadow price exists iff optionwise minimizer intervals intersect.
    Returns a pair of incompatible price requirements for unsupported choices."""
    lower = Fraction(0)
    upper = None
    low_src = "nonnegative price"
    up_src = None
    for name, opts in groups.items():
        ref = next(v for v in opts if v.name == winner["choices"][name])
        for a in opts:
            dw = ref.size - a.size
            dy = a.loss - ref.loss
            if dw == 0:
                if dy < 0:
                    return {
                        "supported": False,
                        "reason": "Cheaper score at the same byte count",
                    }
                continue
            price = Fraction(dy, dw * SCALE)
            if dw < 0 and price > lower:
                lower = price
                low_src = name + " vs " + a.name
            if dw > 0 and (upper is None or price < upper):
                upper = price
                up_src = name + " vs " + a.name
    return dict(
        supported=upper is None or lower <= upper,
        lower_price=str(lower),
        upper_price=None if upper is None else str(upper),
        lower_source=low_src,
        upper_source=up_src,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ledger", type=Path)
    ap.add_argument(
        "--bytes", type=int, required=True, help="Complete file limit including --fixed"
    )
    ap.add_argument("--fixed", type=int, default=0, help="Headers and constant payload")
    ap.add_argument(
        "--risk",
        default="0",
        help="Optional nonnegative penalty times the per-unit standard error",
    )
    ap.add_argument(
        "--tail", help="One large, heterogeneous unit to process last via exact lookup"
    )
    ap.add_argument(
        "--frontier",
        type=Path,
        help="Write nondominated total scores and sizes through the cap",
    )
    ap.add_argument("--out", type=Path, help="Write decision JSON")
    args = ap.parse_args()
    try:
        groups = read_ledger(args.ledger, args.risk)
        result, states = solve(
            groups, args.bytes, args.fixed, args.tail, args.frontier is not None
        )
        result["price_test"] = support_audit(groups, args.fixed, result)
        result["risk_penalty"] = str(args.risk)
        if args.frontier:
            with args.frontier.open("w", newline="") as f:
                a = csv.writer(f)
                a.writerow(["bytes", "loss_in_1e-12_units"])
                a.writerows((s.size, s.loss) for s in states)
        text = json.dumps(result, indent=2) + "\n"
        if args.out:
            args.out.write_text(text)
        else:
            sys.stdout.write(text)
    except (ValueError, InvalidOperation, ArithmeticError, StopIteration, OSError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
