"""Supplementary timing through the shipped Linux AVX2 executable.

Each process restarts, so the timing scope is the first request of the loaded
model. The process, load and tokenize times are excluded by its internal clock.
Parse the reported millisecond and TPS values to displayed precision. No energy.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

import model as M
from evaluate import D, meta, model_file, sha, unique
from measure import SEED, TEST, WARM, host, latin

PATTERN = re.compile(
    r"64 input tokens \| 32 generated \| first token ([\d.]+) ms \| cached ([\d.]+) tokens/s \| total ([\d.]+) tokens/s"
)


def convert(exe, tokenfile, tok, row):
    text = tok.decode(row.tolist())
    if tok.encode(text, add_special_tokens=False).ids != row.tolist():
        raise ValueError("Text does not round-trip")
    if not text or "\x00" in text:
        raise ValueError("Need a command-line compatible prompt")
    return text


def invoke(exe, tokenfile, file, prompt):
    p = subprocess.run(
        [
            str(exe),
            "--tokens",
            str(tokenfile),
            "--model",
            str(file),
            "--prompt",
            prompt,
            "--threads",
            "4",
            "--count",
            "32",
            "--ids",
            "--fixed",
        ],
        check=True,
        capture_output=True,
        timeout=240,
    )
    y = np.array(list(map(int, p.stdout.split())), dtype="<i4")
    assert len(y) == 32 and y.min() >= 0 and y.max() < 50257
    a = PATTERN.search(p.stderr.decode("utf8"))
    if not a:
        raise RuntimeError("Check tokenization or executable version")
    pre, rate, tps = map(float, a.groups())
    if abs(32 / (pre * 0.001 + 31 / rate) - tps) / tps >= 0.0005:
        raise ValueError("Inconsistent endpoints")
    return dict(
        prefill_ns=round(pre * 1e6),
        decode_ns=round(31e9 / rate),
        mid_read_ns=0,
        prefill_uj="",
        decode_uj="",
        generated_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        displayed_tps=tps,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=Path("runtime/bin/PrecisionGPT"))
    p.add_argument("--tokens", type=Path, default=Path("runtime/tokens.bin"))
    p.add_argument("--out", type=Path, default=D / "timing_native")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose a new directory")
    a.out.mkdir(exist_ok=True, parents=True)
    v = meta()
    digest = sha(D / "frozen.json")
    labels = unique(["projected", "swap", v["strongest"], "matched", "historical", "compact"])
    models = {k: model_file(k, v["arms"][k]) for k in labels}
    order = latin(labels, TEST)
    warm, _, _ = M.panels("validation", WARM, offset=1560)
    x, _, ids = M.panels("test", TEST, offset=2100)
    tok = M.tok()
    prompts = [convert(a.exe, a.tokens, tok, r) for r in x]
    warmups = [convert(a.exe, a.tokens, tok, r) for r in warm]
    system = host()
    system.update(
        clock="std::chrono::steady_clock, displayed to 0.001 ms and 0.001 tokens/s", threads=4
    )
    design = dict(
        seed=SEED,
        labels=labels,
        warmups=WARM,
        inputs=64,
        outputs=32,
        cached_steps=31,
        batch=1,
        requests=TEST,
        cmd="python measure_native.py",
        host=system,
        freeze_sha256=digest,
        order=order,
        energy=None,
        exe_sha256=sha(a.exe),
        tokenizer_sha256=sha(a.tokens),
        scope="AVX2 CLI, first request after loading each model, fresh process. Timer excludes process launch, model loading and tokenization. Derived from displayed CLI times and throughput.",
    )
    (a.out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    for j, prompt in enumerate(warmups):
        for k in labels:
            invoke(a.exe, a.tokens, models[k], prompt)
        print("warm-up", j + 1, flush=True)
    with (a.out / "requests.csv").open("x", newline="") as stream:
        wr = None
        for j, (prompt, idx, seq) in enumerate(zip(prompts, ids, order, strict=True)):
            for place, k in enumerate(seq):
                v = invoke(a.exe, a.tokens, models[k], prompt)
                item = dict(
                    request=j, window_id=idx, order=place, arm=k, **v, freeze_sha256=digest
                )
                if wr is None:
                    wr = csv.DictWriter(stream, fieldnames=list(item))
                    wr.writeheader()
                wr.writerow(item)
            stream.flush()
            print(j + 1, "/", TEST, flush=True)


if __name__ == "__main__":
    main()
