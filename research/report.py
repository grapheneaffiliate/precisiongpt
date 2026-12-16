"""Compute all statistics from frozen, per-example numeric CSVs. No model needed."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from optimizer import read_ledger

D = Path("results")
NREP = 10000
SEEDS = dict(wiki=13111, task=13112, timing=13113, transfer=13114, native=13115)


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def grab(file):
    return json.loads(Path(file).read_text())


def rows(f):
    with Path(f).open(newline="") as g:
        return list(csv.DictReader(g))


def safe_write(f, o):
    f = Path(f)
    tmp = f.with_suffix(".writing")
    tmp.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")
    tmp.replace(f)


def columns(records, k, scale=1.0):
    result = np.array([float(r[k]) for r in records]) * scale
    assert np.isfinite(result).all()
    return result


def collect(src, keys, idkey, n, match=None):
    data = {k: rows(src / (k + ".csv")) for k in keys}
    ids = [int(v[idkey]) for v in next(iter(data.values()))]
    assert len(ids) == n and len(set(ids)) == n
    for k, values in data.items():
        assert [int(v[idkey]) for v in values] == ids, (src, k)
        if match:
            name, d = match
            assert all(r[name] == d for r in values)
    return data, ids


def boot(name, n):
    # Reuse exact row indices for every paired contrast on this panel.
    return np.random.default_rng(SEEDS[name]).integers(n, size=(NREP, n))


def mean_interval(point, b):
    q = np.quantile(b, [0.025, 0.05, 0.95, 0.975], method="linear")
    return {
        "value": float(point),
        "ci95": [float(q[0]), float(q[3])],
        "lower95_one_sided": float(q[1]),
        "upper95_one_sided": float(q[2]),
    }


def means(x, idx):
    return x.mean(), x[idx].mean(1)


def difference(a, b):
    return mean_interval(a[0] - b[0], a[1] - b[1])


def ratio(a, b):
    assert b[0] > 0 and np.min(b[1]) > 0
    return mean_interval(a[0] / b[0], a[1] / b[1])


def estimates(rows0, idx):
    x = columns(rows0, "KL_nats")
    nll = columns(rows0, "NLL_nats")
    n, b = means(nll, idx)
    kl = means(x, idx)
    return (
        dict(
            kl=mean_interval(*kl),
            nll=mean_interval(n, b),
            ppl=mean_interval(math.exp(n), np.exp(b)),
            top1_pct=float(columns(rows0, "top1_count").mean() / 64 * 100),
            teacher_agreement_pct=float(columns(rows0, "agreement_count").mean() / 64 * 100),
        ),
        kl,
        (n, b),
    )


def outcomes(f):
    arms = f["arms"]
    data, ids = collect(
        D / "windows",
        list(arms),
        "window_id",
        128,
        ("freeze_sha256", digest(D / "frozen.json")),
    )
    idx = boot("wiki", len(ids))
    ledger = read_ledger(D / "ledger.csv")
    cost = {(k, a.name): a.loss for k, ops in ledger.items() for a in ops}
    c = {}
    m = {}
    nll = {}
    for key, rows0 in data.items():
        info = arms[key]
        c[key], m[key], nll[key] = estimates(rows0, idx)
        c[key].update({k: info[k] for k in ["bytes", "head", "body", "sha256", "tuning"]})
        try:
            add = sum(cost[(u, s)] for u, s in info["choices"].items()) / 1e12
        except KeyError:
            add = None
        c[key]["mean_calibration_sum"] = add
        if add and key != "teacher":
            c[key]["end_to_end_minus_calibration_relative"] = (m[key][0] - add) / add
    primary = ["projected", "compact"]
    comparisons = {}
    for a in primary:
        comparisons[a] = {}
        for k in arms:
            if k == a:
                continue
            diff = difference(nll[a], nll[k])
            x = dict(
                nll_gap=diff,
                ppl_ratio=mean_interval(
                    math.exp(nll[a][0] - nll[k][0]), np.exp(nll[a][1] - nll[k][1])
                ),
            )
            if k != "teacher":
                x["kl_ratio"] = ratio(m[a], m[k])
                x["kl_reduction_pct"] = 100 * (1 - x["kl_ratio"]["value"])
                x["kl_win_count"] = int(
                    (columns(data[a], "KL_nats") < columns(data[k], "KL_nats")).sum()
                )
                x["bytes_saved_pct"] = 100 * (1 - arms[a]["bytes"] / arms[k]["bytes"])
            comparisons[a][k] = x
    return dict(
        models=c,
        compared=comparisons,
        wiki_windows=len(ids),
        wiki_positions=64 * len(ids),
        pre_beats_swap_kl=bool(
            comparisons["projected"]["swap"]["kl_ratio"]["upper95_one_sided"] < 1
        ),
    )


def add_tasks(f, o):
    lst = list(
        dict.fromkeys(
            [
                "projected",
                "matched",
                f["strongest"],
                "compact",
                "historical",
                "swap",
                "earlier_mixed",
                "teacher",
            ]
        )
    )
    data, ids = collect(
        D / "tasks", lst, "id", 1024, ("freeze_sha256", digest(D / "frozen.json"))
    )
    ix = boot("task", len(ids))
    o["lambada_examples"] = len(ids)
    m = {}
    for k in lst:
        y = columns(data[k], "exact")
        assert np.isin(y, [0, 1]).all() and np.array_equal(
            columns(data[k], "word_tokens"), columns(data[lst[0]], "word_tokens")
        )
        m[k] = means(100 * y, ix)
        o["models"][k].update(correct=int(y.sum()), task_pct=mean_interval(*m[k]))
    for key in o["compared"]:
        for k in lst:
            if k == key:
                continue
            row = o["compared"][key][k]
            gap = difference(m[key], m[k])
            row["task_gap_pp"] = gap
            a = columns(data[key], "exact") - columns(data[k], "exact")
            row["task_wins_losses"] = [int((a == 1).sum()), int((a == -1).sum())]
            if "kl_ratio" in row:
                row["overall_quality_gate"] = bool(
                    gap["lower95_one_sided"] >= -2 and row["kl_ratio"]["upper95_one_sided"] <= 1
                )


def times(folder):
    design = grab(folder / "design.json")
    tab = rows(folder / "requests.csv")
    freeze = digest(D / "frozen.json")
    if not all(r["freeze_sha256"] == freeze == design["freeze_sha256"] for r in tab):
        raise ValueError("Freeze mismatch in timing")
    arms = design["labels"]
    n = design["requests"]
    idx = boot("timing", n)
    assert len(tab) == n * len(arms)
    out = dict(design=design, arms={}, compared={})
    m = {}
    ids = None
    for k in arms:
        rr = sorted([r for r in tab if r["arm"] == k], key=lambda v: int(v["request"]))
        assert [int(v["request"]) for v in rr] == list(range(n))
        assert all(v["arm"] == design["order"][int(v["request"])][int(v["order"])] for v in rr)
        assert set(Counter(v["order"] for v in rr).values()) == {n // len(arms)}
        if ids is None:
            ids = [r["window_id"] for r in rr]
        assert len(set(ids)) == n and [r["window_id"] for r in rr] == ids
        a = columns(rr, "prefill_ns", 1e-9)
        d = columns(rr, "decode_ns", 1e-9)
        assert a.min() > 0 and d.min() > 0
        mt = means(a + d, idx)
        md = means(d, idx)
        ma = means(a, idx)
        m[k] = dict(prefill=ma, decode=md, total=mt)
        e = None
        if design["energy"] is not None:
            ep = columns(rr, "prefill_uj", 1e-6)
            ed = columns(rr, "decode_uj", 1e-6)
            assert ep.min() > 0 and ed.min() > 0
            m[k].update(
                energy_total=means(ep + ed, idx),
                energy_prefill=means(ep, idx),
                energy_decode=means(ed, idx),
            )
            e = dict(
                prefill_j_per_request=mean_interval(*means(ep, idx)),
                prefill_j_per_input_token=mean_interval(*means(ep / 64, idx)),
                cached_j_per_token=mean_interval(*means(ed / 31, idx)),
                request_j=mean_interval(*means(ep + ed, idx)),
                total_j_per_generated=mean_interval(*means((ep + ed) / 32, idx)),
            )
        else:
            assert all(v["prefill_uj"] == v["decode_uj"] == "" for v in rr)
        out["arms"][k] = dict(
            ttft_ms=mean_interval(*means(1000 * a, idx)),
            cached_ms_per_token=mean_interval(*means(1000 * d / 31, idx)),
            cached_tps=mean_interval(31 / md[0], 31 / md[1]),
            total_tps=mean_interval(32 / mt[0], 32 / mt[1]),
            prefill_input_tps=mean_interval(64 / ma[0], 64 / ma[1]),
            ttft_p95_ms=float(np.quantile(a, 0.95) * 1000),
            cached_mean_step_p95_ms=float(np.quantile(d / 31, 0.95) * 1000),
            request_ms=mean_interval(*means(1000 * (a + d), idx)),
            request_p95_ms=float(np.quantile(a + d, 0.95) * 1000),
            energy=e,
        )
    for k in arms:
        if k == "projected":
            continue
        m0 = m["projected"]
        mk = m[k]
        comparison = {
            field + "_time_ratio": ratio(m0[field], mk[field])
            for field in ("prefill", "decode", "total")
        }
        comparison["total_tps_ratio"] = ratio(mk["total"], m0["total"])
        comparison["decode_tps_ratio"] = ratio(mk["decode"], m0["decode"])
        if design["energy"] is not None:
            for f in ["energy_prefill", "energy_decode", "energy_total"]:
                comparison[f + "_ratio"] = ratio(m0[f], mk[f])
        out["compared"][k] = comparison
    gates = {}
    for comp in ("historical", "coord", "matched"):
        if comp not in out["arms"]:
            continue
        a, b = out["arms"]["projected"], out["arms"][comp]
        ttft = a["ttft_p95_ms"] / b["ttft_p95_ms"]
        lat = a["cached_ms_per_token"]["value"] / b["cached_ms_per_token"]["value"]
        gates[comp] = dict(
            ttft_p95_ratio=ttft,
            mean_cached_latency_ratio=lat,
            latency_pass=bool(max(ttft, lat) <= 1.05),
            throughput_pass=bool(
                out["compared"][comp]["total_tps_ratio"]["lower95_one_sided"] > 1
            ),
        )
    out["provisional_latency"] = gates
    return out


def transfer():
    g = D / "transfer"
    design = grab(g / "design.json")
    labels = ["teacher", *design["variants"]]
    data, ix = collect(g, labels, "window_id", 64, ("extension_sha256", digest("extension.md")))
    assert ix == design["test"]
    idx = boot("transfer", 64)
    h = {}
    b = {}
    m = {}
    for k, r in data.items():
        h[k] = means(columns(r, "head_only_kl"), idx)
        b[k] = means(columns(r, "KL_nats"), idx)
        loss = means(columns(r, "NLL_nats"), idx)
        m[k] = dict(
            head_only=mean_interval(*h[k]),
            kl=mean_interval(*b[k]),
            nll=mean_interval(*loss),
            top1_count=int(columns(r, "top1_count").sum()),
            teacher_agreement=int(columns(r, "agreement_count").sum()),
            table_bytes=design["raw_bytes"]
            if k == "teacher"
            else design["variants"][k]["bytes"],
        )
    comp = {
        k: dict(kl_ratio=ratio(b["projected"], b[k]), head_kl_ratio=ratio(h["projected"], h[k]))
        for k in labels
        if k not in ("projected", "teacher")
    }
    return dict(
        design=design,
        models=m,
        compared=comp,
        pre_beats_swap=bool(comp["swap"]["kl_ratio"]["upper95_one_sided"] < 1),
    )


def native():
    models = {}
    b = boot("native", 128)
    manifest = grab(D / "frozen.json")
    for platform in ("linux", "wine"):
        x = grab(D / ("native_" + platform + "_projected.json"))
        current = {}
        mean = {}
        for key in ["projected", "swap", "coord", "matched"]:
            r = rows(D / "native" / (platform + "_" + key + ".csv"))
            assert len(r) == 128 and [v["window_id"] for v in r] == [
                v["window_id"] for v in rows(D / "windows" / "teacher.csv")
            ]
            assert all(
                v["exe_sha256"] == x["executable_sha256"]
                and v["model_sha256"] == manifest["arms"][key]["sha256"]
                for v in r
            )
            mean[key] = means(columns(r, "teacher_kl"), b)
            current[key] = dict(
                kl=mean_interval(*mean[key]),
                agreement=int(columns(r, "teacher_agree").sum()),
                correct=int(columns(r, "correct").sum()),
                research_kl=mean_interval(*means(columns(r, "research_projected_kl"), b)),
                research_agree=int(columns(r, "research_projected_agree").sum()),
            )
        models[platform] = dict(
            validation=x,
            models=current,
            compared={k: ratio(mean["projected"], mean[k]) for k in mean if k != "projected"},
        )
    return models


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--partial", action="store_true", help="Only report the measured test-window stage"
    )
    p.add_argument("--timing", type=Path, default=D / "timing")
    p.add_argument(
        "--timing-only", action="store_true", help="Read a new timing and optional energy run"
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.timing_only:
        r = times(a.timing)
        if a.out:
            safe_write(a.out, r)
        else:
            print(json.dumps(r, indent=2))
        return
    f = grab(D / "frozen.json")
    assert f["ledger_sha256"] == digest(D / "ledger.csv") and f["protocol_sha256"] == digest(
        "experiment.md"
    )
    o = outcomes(f)
    o.update(
        freeze_sha256=digest(D / "frozen.json"),
        protocol_sha256=digest("experiment.md"),
        extension_sha256=digest("extension.md"),
        budget_bytes=f["primary_cap"],
        tuned_challenger=f["strongest"],
        bootstrap=dict(
            replicates=NREP,
            seeds=SEEDS,
            interval="paired percentile, resample whole requests, windows or tasks",
        ),
    )
    if not a.partial:
        add_tasks(f, o)
        o.update(
            transfer=transfer(),
            native=native(),
            timing=times(a.timing),
            mechanism=grab(D / "mechanism.json"),
            solver_checks=grab(D / "solver_checks.json"),
            reorder_tests=grab(D / "reorder_checks.json"),
            timing_native=times(D / "timing_native"),
            timing_protocol_sha256=digest("timing_protocol.md"),
            mask_search=grab(D / "mask_refined.json"),
            mask_exhaustive=grab(D / "mask_check.json"),
            mask_protocol_sha256=digest("mask_test.md"),
        )
        from check_certificate import verify

        o["certified"] = verify()
        o["certified"]["input_hash"] = grab(D / "proof_input.json")["file_sha256"]
        o["scope"] = (
            "All figures here are for the named model, runtime and panels. Stored size is in bytes, KL in nats. Energy was unavailable for these runs."
        )
    for k, v in o["models"].items():
        print(
            k,
            v["bytes"],
            "KL %.6f" % v["kl"]["value"],
            "PPL %.3f" % v["ppl"]["value"],
            "exact",
            v.get("correct", "-"),
        )
    safe_write(a.out or D / ("interim.json" if a.partial else "report.json"), o)


if __name__ == "__main__":
    main()
