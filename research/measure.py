"""One-process, paired and position-balanced request timing. No power estimates.

An optional --counter must be a readable package energy_uj. It is a gross
package boundary and includes other work on the same socket. Run with sole use
of the metered CPU package and pin the workload to it before interpreting energy.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

import model as M
from evaluate import D, from_manifest, meta, sha, unique

WARM = 3
TEST = 24
SEED = 241216


def sysinfo(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def host():
    raw = sysinfo("/proc/cpuinfo") or ""
    return {
        "os": platform.system() + " " + platform.release(),
        "arch": platform.machine(),
        "cpu": next(
            (
                q.split(":", 1)[-1].strip()
                for q in raw.splitlines()
                if q.startswith("model name")
            ),
            platform.processor(),
        ),
        "logical_cpus": os.cpu_count(),
        "allowed": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "quota": sysinfo("/sys/fs/cgroup/cpu.max"),
        "python": sys.version.split()[0],
        "torch": t.__version__,
        "numpy": np.__version__,
        "omp_wait_policy": os.getenv("OMP_WAIT_POLICY"),
        "threads": M.THREADS,
        "clock": time.get_clock_info("perf_counter").implementation,
    }


class Package:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.label = (self.path.parent / "name").read_text().strip()
        if self.path.name != "energy_uj" or not self.label.startswith("package-"):
            raise ValueError("Choose the energy_uj at one CPU package boundary")
        self.limit = int((self.path.parent / "max_energy_range_uj").read_text())
        if not self.limit > 0:
            raise ValueError("Package counter has no valid wrap range")
        self.read()

    def read(self):
        val = int(self.path.read_text())
        if not 0 <= val <= self.limit:
            raise ValueError("Counter out of range")
        return val

    def difference(self, a, b):
        # A single phase must be far shorter than the wrap time.
        delta = (b - a) % self.limit
        if delta == 0 or delta >= self.limit / 2:
            raise ValueError("Zero or ambiguous package-counter delta")
        return delta


def latin(labels, count, seed=SEED):
    g = random.Random(seed)
    result = []
    n = len(labels)
    while len(result) < count:
        rows = list(range(n))
        g.shuffle(rows)
        base = list(labels)
        g.shuffle(base)
        perm = list(range(n))
        g.shuffle(perm)
        for offset in rows:
            result.append([base[(offset + i) % n] for i in perm])
    return result[:count]


def run(w, ids, counter=None):
    e0 = counter.read() if counter else None
    a = time.perf_counter_ns()
    first, kv = M.prefill(ids, w)
    b = time.perf_counter_ns()
    e1 = counter.read() if counter else None
    c = time.perf_counter_ns()
    y = M.decode(first, kv, w, 31)
    end = time.perf_counter_ns()
    e2 = counter.read() if counter else None
    assert a < b <= c < end and tuple(y.shape) == (1, 32)
    return dict(
        prefill_ns=b - a,
        decode_ns=end - c,
        mid_read_ns=c - b,
        prefill_uj=counter.difference(e0, e1) if counter else "",
        decode_uj=counter.difference(e1, e2) if counter else "",
        generated_sha256=hashlib.sha256(y.numpy().astype("<i4").tobytes()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--counter",
        help="Optional RAPL package energy_uj path. No default and no privileged reads.",
    )
    p.add_argument("--out", type=Path, default=D / "timing", help="Choose a new folder per run")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose a new, empty folder for timing")
    a.out.mkdir(parents=True, exist_ok=True)
    v = meta()
    digest = sha(D / "frozen.json")
    labels = unique(["projected", "swap", v["strongest"], "matched", "historical", "compact"])
    order = latin(labels, TEST)
    assert TEST % len(labels) == 0 and all(
        [
            sum(x[i] == k for x in order) == TEST // len(labels)
            for i in range(len(labels))
            for k in labels
        ]
    )
    warm, _, _ = M.panels("validation", WARM, offset=1560)
    x, _, ids = M.panels("test", TEST, offset=2100)
    counter = Package(a.counter) if a.counter else None
    info = dict(
        seed=SEED,
        labels=labels,
        warmups=WARM,
        inputs=64,
        outputs=32,
        cached_steps=31,
        batch=1,
        requests=TEST,
        cmd="python measure.py",
        host=host(),
        freeze_sha256=digest,
        order=order,
        energy=None
        if not counter
        else dict(
            name=counter.label,
            range_uj=counter.limit,
            boundary="Gross CPU package. Each delta includes counter read overhead and other activity on this package.",
        ),
    )
    (a.out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    models = {k: from_manifest(k, v) for k in labels}
    print("Warming", labels, info["host"], flush=True)
    for row in warm:
        for k in labels:
            run(models[k], row[None])
    gc.collect()
    gc.disable()
    out = []
    try:
        with (a.out / "requests.csv").open("x", newline="") as f:
            for j, (row, idx, seq) in enumerate(zip(x, ids, order, strict=True)):
                for place, k in enumerate(seq):
                    v = run(models[k], row[None], counter)
                    item = dict(
                        request=j, window_id=idx, order=place, arm=k, **v, freeze_sha256=digest
                    )
                    if not out:
                        wr = csv.DictWriter(f, fieldnames=list(item))
                        wr.writeheader()
                    wr.writerow(item)
                    out.append(item)
                f.flush()
                print(j + 1, "/", TEST, flush=True)
    finally:
        gc.enable()
    for k in labels:
        rows = [r for r in out if r["arm"] == k]
        n = len(rows)
        a0 = sum(r["prefill_ns"] for r in rows) / 1e9
        d = sum(r["decode_ns"] for r in rows) / 1e9
        print(
            k,
            "prefill ms %.2f" % (a0 / n * 1e3),
            "cached %.3f tok/s" % (31 * n / d),
            "generated %.3f tok/s" % (32 * n / (a0 + d)),
        )


if __name__ == "__main__":
    main()
