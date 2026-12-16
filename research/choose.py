"""Select only on the development split, then freeze maps before evaluation."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch as t

import model as M
from artifact import TABLE, fixed_bytes, load, save, sha, size_of
from calibrate import BODY, CACHE, LAYERS, D, make_bank, stats
from optimizer import read_ledger, solve, support_audit
from tables import METHODS, RANKS, VOCAB_FORMATS, Vocabulary

PRIMARY = 92_426_112
COMPACT = 80_000_000
TUNE = (24, 1152)
RISKS = ("0", "0.5", "2")
FAMILIES = {
    "plain": {"plain", "center"},
    "post": {"post"},
    "coord": {"coord"},
    "projected": {"pca", "oblique"},
    "compact": {"pca", "oblique"},
}


def write(name, v):
    (D / name).write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def ledger():
    a = (D / "body_calibration.csv").read_text().splitlines()
    b = (D / "table_calibration.csv").read_text().splitlines()
    if not (
        a[0] == b[0]
        and len(a) == 1 + len(LAYERS) * len(BODY)
        and len(b) == 2 + len(VOCAB_FORMATS) * (2 + len(RANKS) * len(METHODS))
    ):
        raise RuntimeError("Run the full calibration tables before selection")
    (D / "ledger.csv").write_text("\n".join(a + b[1:]) + "\n")


def method(c):
    return c.split("/")[1] if "/" in c else c


def proposal(groups, cap, family, risk, body=None):
    g = {
        k: [
            a
            for a in v
            if (
                method(a.name) in FAMILIES[family]
                if k == TABLE
                else body is None or a.name == body
            )
        ]
        for k, v in groups.items()
    }
    if cap < fixed_bytes() + sum(min(a.size for a in v) for v in g.values()):
        return None
    r, _ = solve(g, cap, fixed_bytes(), tail=TABLE)
    r["audit"] = support_audit(g, fixed_bytes(), r)
    r.update(risk=risk, family=family)
    return r


def generate():
    ledger()
    candidates = []
    seen = set()
    for z in RISKS:
        groups = read_ledger(D / "ledger.csv", z)
        for family in FAMILIES:
            cap = COMPACT if family == "compact" else PRIMARY
            v = proposal(groups, cap, family, z)
            if v is None:
                raise RuntimeError("Unexpected infeasibility")
            key = (family, tuple(v["choices"].values()))
            if key not in seen:
                seen.add(key)
                candidates.append(v)
        for fmt in BODY:
            v = proposal(groups, PRIMARY, "projected", z, body=fmt)
            if v is None:
                continue
            v["family"] = "uniform_guard"
            key = ("uniform_guard", tuple(v["choices"].values()))
            if key not in seen:
                seen.add(key)
                candidates.append(v)
    write("proposals.json", candidates)
    return candidates


class Builder:
    def __init__(self):
        self.w = M.reference()
        self.st = stats(self.w)
        self.vocab = Vocabulary(self.w, self.st)
        self.banks = {}

    def build(self, choices):
        if set(choices) != set(LAYERS) | {TABLE}:
            raise ValueError("Expected 48 projections and vocabulary")
        w = self.w.copy()
        for k in LAYERS:
            code = choices[k]
            if code == "fp32":
                continue
            fmt = code.replace("raw-", "")
            if code not in self.banks:
                self.banks[code] = make_bank(self.w, self.st, fmt, not code.startswith("raw-"))
            w[k] = self.banks[code][k]
        w[TABLE] = self.vocab.get(choices[TABLE])
        return w


def plain(body, fmt):
    return {**{k: body for k in LAYERS}, TABLE: fmt}


def baselines():
    v = json.loads(Path("previous_maps.json").read_text())["unrestricted"]
    last = {
        k: {"3": "raw-Q3_K", "4": "Q4_0", "5": "Q5_0"}[b]
        for k, b in zip(LAYERS, v, strict=True)
    }
    return dict(
        teacher=plain("fp32", "fp32"),
        historical=plain("Q4_0", "fp32"),
        earlier_mixed={**last, TABLE: "fp32"},
        matched=plain("Q4_K", "Q8_0/plain/0"),
    )


def swap(p):
    a, m, r = p[TABLE].split("/")
    assert m in ("pca", "oblique")
    return {**p, TABLE: a + ("/post/" if m == "pca" else "/post-oblique/") + r}


def score_tune():
    cand = generate()
    print("unique family proposals", len(cand), "fixed bytes", fixed_bytes(), flush=True)
    # Deduplicate maps shared by families. Cache teacher distributions by window.
    ids, _, ix = M.panels("validation", *TUNE)
    builder = Builder()
    assert set(builder.st["ids"].tolist()).isdisjoint(ix)
    xx = t.cat([M.run(row[None], builder.w) for row in ids])
    yy = xx.double().log_softmax(-1)
    pp = yy.exp()
    del xx

    def score(choices):
        v = builder.build(choices)
        vals = []
        for i, row in enumerate(ids):
            z = M.run(row[None], v).double().log_softmax(-1)
            vals.append(float((pp[i] * (yy[i] - z[0])).sum(-1).mean()))
        if not np.isfinite(vals).all():
            raise ArithmeticError("Nonfinite tuning result")
        return vals, size_of(v)

    seen = {}
    tids = {}
    tic = time.perf_counter()

    def res(choices):
        key = tuple(choices[k] for k in (*LAYERS, TABLE))
        if key not in seen:
            seen[key] = score(choices)
        return seen[key]

    for i, c in enumerate(cand):
        v = c["choices"]
        vals, n = res(v)
        if n != c["bytes"] or n > c["cap"]:
            raise ValueError("Incorrect serialized size estimate")
        c.update(tune=float(np.mean(vals)), windows=vals)
        print(
            i,
            c["family"],
            v[TABLE],
            dict(Counter(v[k] for k in LAYERS)),
            n,
            "%.7f" % c["tune"],
            "risk",
            c["risk"],
            "elapsed",
            round(time.perf_counter() - tic),
            flush=True,
        )
        write("tuning.json", dict(window_ids=ix, proposals=cand))
    choices = baselines()
    for family in (*FAMILIES, "uniform_guard"):
        best = min(
            (v for v in cand if v["family"] == family),
            key=lambda v: (v["tune"], v["bytes"], tuple(v["choices"].values())),
        )
        choices[family] = best["choices"]
        tids[family] = dict(mean=best["tune"], bytes=best["bytes"], risk=best["risk"])
    choices["swap"] = swap(choices["projected"])
    for key in ["matched", "swap"]:
        vals, n = res(choices[key])
        tids[key] = dict(mean=float(np.mean(vals)), bytes=n)
    assert tids["swap"]["bytes"] == tids["projected"]["bytes"]
    assert tids["matched"]["bytes"] == PRIMARY
    # Best same-budget non-proposed comparator. Same-map swap is a separate ablation.
    strongest = min(
        ["matched", "plain", "post", "coord", "uniform_guard"],
        key=lambda k: (tids[k]["mean"], tids[k]["bytes"], k),
    )
    manifest = {}
    (CACHE / "models").mkdir(exist_ok=True)
    for label, c in choices.items():
        model = builder.build(c)
        path = CACHE / "models" / (label + ".bin")
        size = save(model, path)
        r = load(path)
        if not t.equal(M.run(ids[:1], model), M.run(ids[:1], r)):
            raise ValueError("Materialization changed logits")
        manifest[label] = {
            "choices": c,
            "bytes": size,
            "sha256": sha(path),
            "tuning": tids.get(label),
            "body": dict(Counter(c[k] for k in LAYERS)),
            "head": c[TABLE],
        }
        del r
    assert (
        manifest["historical"]["bytes"] == 205805888
        and manifest["earlier_mixed"]["bytes"] == 205663040
    )
    fixed = dict(
        primary_cap=PRIMARY,
        secondary_cap=COMPACT,
        strongest=strongest,
        validation_ids=ix,
        arms=manifest,
        protocol_sha256=sha("experiment.md"),
        ledger_sha256=sha(D / "ledger.csv"),
    )
    write("frozen.json", fixed)
    print("frozen", sha(D / "frozen.json"), strongest, tids, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if "--maps-only" in sys.argv:
        generate()
    else:
        score_tune()
