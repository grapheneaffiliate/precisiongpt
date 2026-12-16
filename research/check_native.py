"""Cross-check CLI BPE and final-token logits against the Python+GGML model."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch as t

import model as M
from artifact import load, sha
from calibrate import CACHE, D
from evaluate import meta, model_file


def invoke(cmd, data=None):
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=300)
    if p.returncode:
        raise RuntimeError((cmd, p.returncode, p.stderr.decode("utf-8", "replace")[:500]))
    return p.stdout.decode("utf-8").splitlines()


def examples():
    base = [
        "",
        "a",
        "Hello world",
        "A 2% increase?",
        "They've decided to go.",
        "我知道",
        "Ωραιο",
        "مرحبا بالعالم",
        "Музыка",
        "⚡🚀éö",
        " e\u0301",
        "a\t\tb",
        "hello    ",
        "I'll be back.",
        "a<|endoftext|>b",
    ]
    g = np.random.default_rng(712)
    alphabet = list("   \t'!?$01894asdfg ABC90é\u0301✨🎭ΩΣВа我您هو")
    return base + ["".join(g.choice(alphabet, int(g.integers(1, 100)))) for _ in range(400)]


def check(cmd, key, tag, tokens):
    v = meta()
    path = model_file(key, v["arms"][key])
    args = [*cmd, "--tokens", str(tokens)]
    ref = M.tok()
    strings = examples()
    observed = invoke([*args, "--encode"], bytes("\n".join(strings) + "\n", "utf8"))
    assert len(observed) == len(strings)
    for s, r in zip(strings, observed, strict=True):
        if list(map(int, r.split())) != ref.encode(s, add_special_tokens=False).ids:
            raise AssertionError(repr(s))
    args.extend(["--model", str(path), "--threads", "4"])
    x = M.panels("validation", 24, offset=1504)[0].tolist()
    x += [[0], [34, 345], [213, 287, 3305], [50256, 5, 20, 321], [50256, 50256, 50256], [50256]]
    w = load(path)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        src = Path(tmp) / "inputs.txt"
        dest = Path(tmp) / "logits.bin"
        src.write_text("".join(" ".join(map(str, row)) + "\n" for row in x))
        got = np.array(
            [int(s) for s in invoke([*args, "--verify", str(src), "--logits", str(dest)])]
        )
        logits = t.from_numpy(np.fromfile(dest, dtype="<f4").reshape(len(x), 50257))
    assert np.array_equal(got, logits.argmax(1).numpy())
    teacher = []
    for row in x:
        u = t.tensor([row])
        cache = [None] * 12
        if len(row) > 1:
            M.run(u[:, :-1], w, slice(-1, None), cache)
        teacher.append(M.run(u[:, -1:], w, slice(-1, None), cache).flatten())
    a = t.stack(teacher)
    kl = M.kl(a, logits)
    assert t.isfinite(kl).all()
    agreement = int((a.argmax(1) == logits.argmax(1)).sum())
    result = {
        "version": tag,
        "model": key,
        "executable_sha256": sha(cmd[-1]),
        "weights_sha256": sha(path),
        "tokens_sha256": sha(tokens),
        "text_cases": len(strings),
        "text_mismatches": 0,
        "n": len(x),
        "argmax_agree": agreement,
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "median_kl": float(kl.median()),
        "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
        "test": "24 validation windows at offset 1504 and six edge prompts. Final position with KV cache when possible. Python to native KL in nats.",
    }
    print(json.dumps(result, indent=2), flush=True)
    (D / ("native_" + tag + "_" + key + ".json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--wine", action="store_true")
    p.add_argument("--tokens", default="runtime/tokens.bin")
    p.add_argument(
        "--model",
        default="projected",
        choices=["teacher", "projected", "compact", "coord", "swap", "matched", "historical"],
    )
    cfg = p.parse_args()
    if not Path(cfg.exe).is_file():
        p.error("Build the selected executable first")
    check(
        ([os.environ["WINELOADER"]] if cfg.wine else []) + [cfg.exe],
        cfg.model,
        "wine" if cfg.wine else "linux",
        cfg.tokens,
    )
