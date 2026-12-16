"""Frozen outcome measurement on paired requests with no retuning."""

from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time

import numpy as np
import torch as t

import model as M
from artifact import load, sha
from calibrate import CACHE, D

WIKI = (128, 1800)
LAM = (1024, 3584)


def meta():
    v = json.loads((D / "frozen.json").read_text())
    if v["protocol_sha256"] != sha("experiment.md") or v["ledger_sha256"] != sha(
        D / "ledger.csv"
    ):
        raise ValueError("Frozen ledger or protocol hash changed")
    return v


def unique(values):
    return list(dict.fromkeys(values))


def task_arms(v):
    return unique(
        [
            "projected",
            "matched",
            v["strongest"],
            "compact",
            "historical",
            "swap",
            "earlier_mixed",
            "teacher",
        ]
    )


def model_file(key, info):
    path = CACHE / "models" / (key + ".bin")
    if path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
        raise ValueError("Artifact mismatch for " + key)
    return path


def from_manifest(key, v):
    return load(model_file(key, v["arms"][key]))


def output(path, header, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    tmp.replace(path)


def ready(path, ids, code):
    if not path.exists():
        return False
    with path.open() as f:
        rows = list(csv.reader(f))
    return [int(r[0]) for r in rows[1:]] == ids and all(r[-1] == code for r in rows[1:])


def wiki(v):
    tic = time.perf_counter()
    x, y, ix = M.panels("test", *WIKI)
    ids = [int(v0) for v0 in ix]
    sha0 = sha(D / "frozen.json")
    f = D / "windows"
    f.mkdir(exist_ok=True)
    arms = v["arms"]
    z0 = []
    w = from_manifest("teacher", v)
    for row in x:
        z0.append(M.run(row[None], w)[0].contiguous())
    del w
    for key in unique(
        ["teacher", "projected", "swap", v["strongest"], "matched", "compact", *arms]
    ):
        path = f / (key + ".csv")
        if ready(path, ids, sha0):
            print("Previously measured", key, flush=True)
            continue
        w = from_manifest(key, v)
        rows = []
        for j, row in enumerate(x):
            ref = z0[j]
            z = ref if key == "teacher" else M.run(row[None], w)[0]
            p, q = ref.double().log_softmax(-1), z.double().log_softmax(-1)
            loss = (p.exp() * (p - q)).sum(-1).mean().item()
            nll = -q.gather(1, y[j, :, None]).mean().item()
            pred = z.argmax(-1)
            if not (math.isfinite(loss) and math.isfinite(nll) and loss >= -1e-11):
                raise ArithmeticError("Invalid output")
            rows.append(
                (
                    ids[j],
                    loss,
                    nll,
                    int((pred == y[j]).sum()),
                    int((pred == ref.argmax(-1)).sum()),
                    sha0,
                )
            )
        output(
            path,
            [
                "window_id",
                "KL_nats",
                "NLL_nats",
                "top1_count",
                "agreement_count",
                "freeze_sha256",
            ],
            rows,
        )
        print(
            "windows",
            key,
            "KL %.8f" % np.mean([a[1] for a in rows]),
            "ppl %.3f" % math.exp(np.mean([a[2] for a in rows])),
            "elapsed %.1f" % (time.perf_counter() - tic),
            flush=True,
        )
        del w
    del z0


def task(v):
    tic = time.perf_counter()
    prompts = list(M.tasks(LAM[0], offset=LAM[1]))
    ids = [q[0] for q in prompts]
    sha0 = sha(D / "frozen.json")
    f = D / "tasks"
    f.mkdir(exist_ok=True)
    for key in task_arms(v):
        path = f / (key + ".csv")
        if ready(path, ids, sha0):
            print("Previously measured tasks", key, flush=True)
            continue
        w = from_manifest(key, v)
        rows = []
        for index, (idx, tokens, target) in enumerate(prompts):
            z = M.run(tokens, w, slice(-len(target), None))[0]
            if not t.isfinite(z).all():
                raise ArithmeticError("Nonfinite logits")
            hits = int(t.equal(z.argmax(-1), target))
            rows.append((idx, hits, len(target), sha0))
            if (index + 1) % 256 == 0:
                print(
                    "tasks",
                    key,
                    index + 1,
                    "elapsed",
                    round(time.perf_counter() - tic),
                    flush=True,
                )
        output(path, ["id", "exact", "word_tokens", "freeze_sha256"], rows)
        print(
            "tasks",
            key,
            "total",
            sum(r[1] for r in rows),
            "elapsed %.1f" % (time.perf_counter() - tic),
            flush=True,
        )
        del w


def prior():
    v = meta()
    print("FROZEN", sha(D / "frozen.json"), v["strongest"], flush=True)
    if sys.argv[1:] in ([], ["--windows"]):
        wiki(v)
    gc.collect()
    if sys.argv[1:] in ([], ["--tasks"]):
        task(v)


if __name__ == "__main__":
    prior()
