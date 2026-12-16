"""Test binary schedules on actual GPT-2 table operands. See mask_test.md."""

import ctypes as ct
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

import model as M
from artifact import sha
from calibrate import D, stats
from evaluate import from_manifest, meta
from heads import TableFactory, features
from mask_solver import information, logsm, screen, solve
from mechanism import rounded
from reorder import compile_layer, fitted_lift, mask_lift

REFINE = "--refine" in sys.argv


def operand(x, b):
    if b == 15:
        return rounded(x)
    if b != 8:
        raise ValueError("Use Q5_K or Q8_0 for this audit")
    fn = ct.CDLL(str(Path(__file__).resolve().parent / "cpu/liboperand.so")).operand_q8_0
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    x = x.contiguous()
    a = t.empty_like(x)
    if not fn(x.size(0), x.size(1), x.data_ptr(), a.data_ptr()):
        raise ValueError("Need the actual Q8_0 dot operands")
    return a


def samples(w, n, start):
    x, _, ix = M.panels("validation", n, offset=start)
    h = t.cat([features(row[None], w)[0, 7::8] for row in x]).contiguous()
    assert h.shape == (n * 8, 768)
    return h, ix


def affine(fp, zp, A, B, U, h):
    b = zp.b
    block = 256 if b == 15 else 32
    c = h @ B
    a = h - c @ A.T
    e_pre = operand(a, b).double() - a.double()
    e_post = operand(h, b).double() - h.double()
    z = zp.dequant().double()
    target = h.double() @ fp.double().T
    base = (h.double() + e_pre) @ z.T + (h.double() @ B.double()) @ U.double().T
    ds = t.empty((768 // block, len(h), len(z)), dtype=t.float64)
    for j in range(768 // block):
        s = slice(j * block, (j + 1) * block)
        t.mm((e_post - e_pre)[:, s], z[:, s].T, out=ds[j])
    return target.numpy(), base.numpy(), ds.numpy(), block


def measures(zp, mean, A, B, U, h, y, base, ds, block, bitset):
    lift = mask_lift(A, block, bitset)
    adjusted = compile_layer(zp, U, B, lift, mean)
    raw = adjusted(h).double().numpy()
    theory = base.copy()
    for j in range(len(ds)):
        if (bitset >> j) & 1:
            theory += ds[j]
    err = theory - raw
    return dict(
        mask=bitset,
        affine=information(logsm(y), logsm(theory)),
        packed=information(logsm(y), logsm(raw)),
        logit_diff_rms=float(np.mean(err**2) ** 0.5),
        distribution_diff=information(logsm(theory), logsm(raw)),
    )


def check(fp, w, C, fit, reserve, b):
    s = time.perf_counter()
    if b == 15:
        v = meta()
        pre = from_manifest("projected", v)["wte.weight"]
        post = from_manifest("swap", v)["wte.weight"]
        A, B, U, zp, mean = pre.A, pre.B, post.D, pre.Z, pre.mu
    else:
        f = TableFactory(fp, b, True)
        A, B = f.bases(C, "oblique", 8)
        U, zp, mean = f.E @ A, f.Z, f.mu
        del f
    head = dict(
        bit_format="Q8_0" if b == 8 else "Q5_K",
        rank=A.size(1),
        LS_lift_relative_error=float((A - fitted_lift(C, B)).norm() / A.norm()),
    )
    chosen = None
    for label, h in [("fit", fit), ("reserve", reserve)]:
        y, base, ds, block = affine(fp, zp, A, B, U, h)
        print(
            "built",
            label,
            head["bit_format"],
            ds.shape,
            "elapsed",
            round(time.perf_counter() - s),
            flush=True,
        )
        if label == "fit":
            result = (screen if REFINE else solve)(
                y, base, ds, max_evals=4096 if REFINE else 512, max_nodes=2_000_000
            )
            head["search"] = result
            chosen = result["flips"]
            print(
                "Search",
                head["bit_format"],
                {
                    i: result[i]
                    for i in ("flips", "pruned", "evaluated", "complete", "lower", "upper")
                },
                flush=True,
            )
            if b == 15:
                f0 = logsm(y)
                losses = [
                    information(
                        f0,
                        logsm(
                            base + sum((ds[j] for j in range(len(ds)) if i & (1 << j)), start=0)
                        ),
                    )
                    for i in range(1 << len(ds))
                ]
                assert abs(min(losses) - result["upper"]) <= 2e-12
                head["exhaustive_check"] = losses
        table = {}
        for name, m in [("all_pre", 0), ("all_post", (1 << len(ds)) - 1), ("chosen", chosen)]:
            table[name] = measures(zp, mean, A, B, U, h, y, base, ds, block, m)
        head[label] = table
        print("measured", label, {k: z["packed"] for k, z in table.items()}, flush=True)
        del y, base, ds
    return head


def main():
    w = M.reference()
    fp = w["wte.weight"]
    C = stats(w)["head_moment"]
    fit, a = samples(w, 8, 1650)
    reserve, b = samples(w, 16, 1680)
    assert not set(a) & set(b)
    o = dict(mask_protocol_sha256=sha("mask_test.md"), fit_ids=a, reserve_ids=b)
    for i in [15, 8]:
        obj = check(fp, w, C, fit, reserve, i)
        o[obj["bit_format"]] = obj
        (D / ("mask_refined.json" if REFINE else "mask_result.json")).write_text(
            json.dumps(o, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
