"""Run a verified local PrecisionGPT artifact from the Python research path."""

import argparse
import sys
import time
from pathlib import Path

import torch as t

import model as M
from artifact import load, sha
from evaluate import meta, model_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--arm", choices=list(meta()["arms"]), default="projected")
    g.add_argument("--model", type=Path)
    p.add_argument("--sha256", help="Required with --model")
    p.add_argument("--count", default=32, type=int)
    args = p.parse_args()
    if args.model:
        if not args.sha256 or sha(args.model) != args.sha256:
            p.error("Supply the verified SHA-256 of the model")
        file = args.model
    else:
        file = model_file(args.arm, meta()["arms"][args.arm])
    w = load(file)
    tok = M.tok()
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    if not ids or not 1 <= args.count <= 1024 or len(ids) + args.count - 1 > 1024:
        p.error("Need a nonempty prompt within the 1024-position context")
    x = t.tensor([ids])
    a = time.perf_counter()
    first, cache = M.prefill(x, w)
    b = time.perf_counter()
    y = M.decode(first, cache, w, n=args.count - 1)
    c = time.perf_counter()
    text = tok.decode(ids + y[0].tolist())
    print("".join(v if v in "\n\t" or v.isprintable() else " " for v in text))
    print(
        "Fixed-length greedy continuation. %.2f ms to first token, %.2f total tokens/s."
        % ((b - a) * 1000, len(y[0]) / (c - a)),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
