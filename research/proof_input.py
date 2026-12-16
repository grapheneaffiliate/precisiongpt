"""Serialize an exact, compact finite-logit instance for the independent verifier.

Run with PILOT_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1. The first two
tables are the measured float64 teacher and reference logits. Each idealized
displacement equals the dot of one packed Q8_0 row block and a stored dyadic
activation error difference. The verifier also allows +- 2^-38 perturbation in
every such dot. A scratch file can check the stored BLAS numbers against this.
"""

import argparse
import json
import math
import struct

import numpy as np

import model as M
from artifact import sha
from calibrate import CACHE, D, stats
from heads import TableFactory
from mask_experiment import affine, operand, samples
from mask_solver import information, logsm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scratch",
        action="store_true",
        help="Also record all dense BLAS displacements for an independent enclosure check",
    )
    args = p.parse_args()
    if M.THREADS != 1:
        raise RuntimeError("Set PILOT_THREADS=1")
    w = M.reference()
    fp = w["wte.weight"]
    C = stats(w)["head_moment"]
    fit, ids = samples(w, 8, 1650)
    f = TableFactory(fp, 8, True)
    A, B = f.bases(C, "oblique", 8)
    U, zp = f.E @ A, f.Z
    del f
    y, base, ds, block = affine(fp, zp, A, B, U, fit)
    u = fit - (fit @ B) @ A.T
    beta = (
        (operand(fit, 8).double() - fit.double()) - (operand(u, 8).double() - u.double())
    ).numpy()
    exp = max(x.as_integer_ratio()[1].bit_length() - 1 for x in beta.ravel())
    bound = math.ldexp(np.abs(beta).max(), exp)
    print(
        "Exponent",
        exp,
        "largest beta",
        np.abs(beta).max(),
        "integer bits",
        math.log2(bound),
        flush=True,
    )
    print(
        "target and base",
        np.min(y),
        np.max(y),
        np.min(base),
        np.max(base),
        "delta",
        np.nanmax(abs(ds)),
        flush=True,
    )
    assert exp < 128 and bound < 2**62
    vec = np.ldexp(beta, exp).astype("<i8")
    assert np.array_equal(np.ldexp(vec.astype("<f8"), -exp), beta)
    n, v = y.shape
    k = ds.shape[0]
    z = zp.buf.numpy().reshape(v, k, 34)
    scales = z[:, :, :2].copy().view("<f2").reshape(v, k).astype("<f8")
    values = z[:, :, 2:].view("i1")
    assert np.array_equal(
        zp.dequant().numpy().reshape(v, k, block), scales[:, :, None] * values
    )
    folder = CACHE / "proof"
    folder.mkdir(exist_ok=True)
    file = folder / "panel.bin"
    with file.open("wb") as out:
        out.write(struct.pack("<8sIIIII", b"PROOFT24", n, v, k, block, exp))
        y.astype("<f8").tofile(out)
        base.astype("<f8").tofile(out)
        vec.tofile(out)
        scales.tofile(out)
        values.tofile(out)
    if args.scratch:
        ds.astype("<f8").tofile(folder / "observed.bin")
    record = json.loads((D / "mask_refined.json").read_text())
    r = record["Q8_0"]["search"]
    values0 = base + ds[r["flip_indexes"]].sum(0)
    an = information(logsm(y), logsm(base))
    val = information(logsm(y), logsm(values0))
    assert (
        np.array_equal(ids, record["fit_ids"])
        and abs(an - r["anchor"]) < 1e-12
        and abs(val - r["upper"]) < 1e-12
    )
    meta = dict(
        n=n,
        vocab=v,
        changes=k,
        channels_per_change=block,
        exponent=exp,
        file_sha256=sha(file),
        bytes=file.stat().st_size,
        observed_sha256=sha(folder / "observed.bin") if args.scratch else None,
        anchor=an,
        winning_mask=r["flips"],
        winner=val,
        windows=ids,
    )
    print(json.dumps(meta, indent=2))
    (D / "proof_input.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
