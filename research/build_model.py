"""Materialize any bundled map or a map exported from the optimizer.

Rebuilds only the requested GPT-2 model. Run bash build.sh first.
This writes a new directory, leaves the original experiment untouched
and verifies a file round trip and the byte cap.
"""

import argparse
import json
import sys
from pathlib import Path

import torch as t

import model as M
from artifact import fixed_bytes, load, save, sha, size_of
from calibrate import D
from choose import Builder
from evaluate import meta
from export_tokenizer import build as tokenize
from optimizer import read_ledger


def get_map(opt):
    if opt.map:
        v = json.loads(opt.map.read_text())
        choices = v["choices"]
        cap = v["cap"]
        expected = v["bytes"]
        if v.get("fixed") != fixed_bytes():
            raise ValueError("Ledger fixed bytes mismatch")
        if v.get("ledger_sha256") not in (None, sha(D / "ledger.csv")):
            raise ValueError("Ledger digest mismatch")
        ledger = read_ledger(D / "ledger.csv")
        if set(choices) != set(ledger):
            raise ValueError("Map must describe every GPT-2 unit")
        if any(a not in [p.name for p in ledger[k]] for k, a in choices.items()):
            raise ValueError("Unknown unit format")
        code = None
    else:
        v = meta()["arms"][opt.arm]
        choices = v["choices"]
        cap = expected = v["bytes"]
        code = v["sha256"]
    if type(cap) is not int or type(expected) is not int or not 0 < expected <= cap:
        raise ValueError("Invalid byte cap")
    return choices, cap, expected, code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--map", type=Path, help="JSON from the bundled calculator or optimizer.py"
    )
    modes.add_argument("--arm", default="projected", choices=list(meta()["arms"]))
    p.add_argument("--out", type=Path, required=True, help="New or empty directory")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty destination")
    c, cap, size, ref = get_map(a)
    a.out.mkdir(exist_ok=True, parents=True)
    builder = Builder()
    w = builder.build(c)
    if size_of(w) != size:
        raise ValueError("Actual representation differs from ledger")
    target = a.out / "model.bin"
    n = save(w, target)
    x = M.panels("validation", 1, offset=1610)[0]
    if n != size or n > cap or not t.equal(M.run(x, w), M.run(x, load(target))):
        raise ArithmeticError("Serialization mismatch")
    tokenize(out=a.out / "tokens.bin")
    control = sha(target)
    audit = dict(
        choices=c,
        cap=cap,
        bytes=n,
        sha256=control,
        tokenizer_sha256=sha(a.out / "tokens.bin"),
        matches_frozen_hash=(None if ref is None else ref == control),
        expected_sha256=ref,
        test="Exact logits before and after serialization on one validation window",
    )
    (a.out / "build.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Verified size", n, "cap", cap, "SHA-256", control)
    if ref and ref != control:
        print(
            "Different arithmetic produced different bytes. Remeasure before comparing results.",
            file=sys.stderr,
        )
    print("Use --model", target, "--tokens", a.out / "tokens.bin")


if __name__ == "__main__":
    main()
