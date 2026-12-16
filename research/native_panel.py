"""Re-evaluate the shipped CPU program on cached-token predictions."""

import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch as t

import model as M
from evaluate import CACHE, WIKI, D, from_manifest, meta, model_file, output, sha


def reference(x, key, v):
    model = from_manifest(key, v)
    last = []
    for row in x:
        c = [None] * 12
        M.run(row[None, :-1], model, slice(-1, None), c)
        last.append(M.run(row[None, -1:], model, slice(-1, None), c).flatten())
    return t.stack(last)


def infer(exe, wine, weights, x):
    """Use only the shipped command interface."""
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        src = Path(tmp) / "case.txt"
        dest = Path(tmp) / "out.bin"
        src.write_text("".join(" ".join(map(str, row)) + "\n" for row in x.tolist()))
        command = ([os.environ["WINELOADER"]] if wine else []) + [
            str(exe),
            "--threads",
            "4",
            "--tokens",
            "runtime/tokens.bin",
            "--model",
            str(weights),
            "--verify",
            str(src),
            "--logits",
            str(dest),
        ]
        result = subprocess.run(command, capture_output=True, timeout=900)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf8", "replace")[:500])
        z = t.from_numpy(np.fromfile(dest, dtype="<f4").reshape(len(x), 50257))
        assert (
            t.isfinite(z).all()
            and [int(s) for s in result.stdout.split()] == z.argmax(-1).tolist()
        )
        return z


def main():
    tic = time.perf_counter()
    out = D / "native"
    out.mkdir(exist_ok=True)
    x, y, ids = M.panels("test", *WIKI)
    v = meta()
    base = reference(x, "teacher", v)
    control = reference(x, "projected", v)
    rows = []
    for exe, wine in [
        (Path("runtime/bin/PrecisionGPT"), False),
        (Path("runtime/bin/PrecisionGPT.exe"), True),
    ]:
        mode = "wine" if wine else "linux"
        if mode not in sys.argv[1:] and len(sys.argv) > 1:
            continue
        digest = sha(exe)
        for key in ["projected", "swap", "matched", "coord"]:
            file = out / (mode + "_" + key + ".csv")
            if file.exists():
                with file.open() as f:
                    a = list(csv.DictReader(f))
                if [int(r["window_id"]) for r in a] == ids and all(
                    r["exe_sha256"] == digest and r["model_sha256"] == v["arms"][key]["sha256"]
                    for r in a
                ):
                    print("Previously measured", mode, key, flush=True)
                    continue
            z = infer(exe, wine, model_file(key, v["arms"][key]), x)
            q = M.kl(base, z)
            d = M.kl(control, z)
            j = z.argmax(1)
            m = (j == base.argmax(1)).int()
            a = (j == control.argmax(1)).int()
            acc = (j == y[:, -1]).int()
            rows = [
                (
                    idx,
                    float(q[i]),
                    int(m[i]),
                    int(acc[i]),
                    float(d[i]),
                    int(a[i]),
                    digest,
                    v["arms"][key]["sha256"],
                )
                for i, idx in enumerate(ids)
            ]
            output(
                file,
                [
                    "window_id",
                    "teacher_kl",
                    "teacher_agree",
                    "correct",
                    "research_projected_kl",
                    "research_projected_agree",
                    "exe_sha256",
                    "model_sha256",
                ],
                rows,
            )
            print(
                mode,
                key,
                "KL",
                float(q.mean()),
                "top1",
                int(m.sum()),
                "dev",
                float(d.mean()),
                "same",
                int(a.sum()),
                "elapsed",
                round(time.perf_counter() - tic),
                flush=True,
            )


if __name__ == "__main__":
    main()
