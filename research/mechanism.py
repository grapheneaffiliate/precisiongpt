"""Activation-rounding mechanism check on held-out hidden states, fixed input."""

import ctypes as ct
import json
from pathlib import Path

import torch as t

import model as M
from evaluate import WIKI, D, from_manifest, meta, sha
from heads import features


def rounded(h):
    fn = ct.CDLL(str(Path(__file__).resolve().parent / "cpu/liboperand.so")).operand_q8_k
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    x = h.contiguous()
    y = t.empty_like(x)
    assert (
        x.ndim == 2 and x.dtype == t.float32 and x.device.type == "cpu" and x.size(1) % 256 == 0
    )
    if not fn(x.size(0), x.size(1), x.data_ptr(), y.data_ptr()):
        raise ValueError("Need valid Q5_K with Q8_K operands")
    return y


def run():
    v = meta()
    model = from_manifest("projected", v)
    ref = from_manifest("teacher", v)["wte.weight"]
    control = from_manifest("swap", v)
    for k in M.PROJ:
        assert t.equal(model[k].buf, control[k].buf)
    pre, post = [w["wte.weight"] for w in (model, control)]
    assert pre.Z.b == post.Z.b == 15 and pre.r == post.r == 8 and not pre.post and post.post
    for a, b in [(pre.A, post.A), (pre.B, post.B), (pre.mu, post.mu), (pre.Z.buf, post.Z.buf)]:
        assert t.equal(a, b)
    del control
    z = pre.Z.dequant()
    A, B = pre.A, pre.B
    Wpre = z + (pre.D - z @ A) @ B.T
    Wpost = z + post.D @ B.T
    N = z.shape[0]
    err = Wpre - Wpost
    q = t.arange(N)
    diff = pre.lookup(q) - post.lookup(q)
    result = dict(
        n_rows=N,
        rank=A.shape[1],
        lookup_abs_max=float(diff.abs().max()),
        matrix_abs_max=float(err.abs().max()),
        matrix_fro_rel=float(err.double().norm() / Wpost.double().norm()),
        biorthogonality_absmax=float(
            (B.double().T @ A.double() - t.eye(A.size(1))).abs().max()
        ),
        weight_sha=v["arms"]["projected"]["sha256"],
        swap_sha=v["arms"]["swap"]["sha256"],
    )
    del err, diff
    x, _, ix = M.panels("test", 16, offset=WIKI[1])
    h = t.cat([features(row[None], model)[0, 7::8] for row in x]).contiguous()
    assert h.shape == (128, 768)
    a = h - (h @ B) @ A.T
    pre_operand = rounded(a)
    post_operand = rounded(h)
    ep = pre_operand - a
    eo = post_operand - h
    logits_pre = pre(h)
    logits_post = post(h)
    # Compute the two terms independently from materialized Q8_K blocks.
    actual = logits_pre.double() - logits_post.double()
    predicted = (ep.double() - eo.double()) @ z.double().T
    no_pre = h.double() @ Wpre.double().T
    no_post = h.double() @ Wpost.double().T
    ideal = h.double() @ (ref - pre.mu).double().T

    def rms(x):
        return x.double().square().mean().sqrt().item()

    def kl(y, u):
        return M.kl(y, u).mean().item()

    result.update(
        window_ids=ix,
        positions=list(range(7, 64, 8)),
        n_states=len(h),
        operand_pre_rms=rms(ep),
        operand_post_rms=rms(eo),
        logit_pre_vs_post_rms=rms(actual),
        predicted_logit_rms=rms(predicted),
        residual_rms=rms(actual - predicted),
        residual_relative_rms=rms(actual - predicted) / rms(actual),
        pre_vs_post_kl_unrounded=kl(no_pre, no_post),
        pre_vs_post_kl_actual=kl(logits_pre, logits_post),
        ideal_to_pre_kl=kl(ideal, logits_pre),
        ideal_to_post_kl=kl(ideal, logits_post),
        ideal_to_unrounded_kl=kl(ideal, no_pre),
        theorem_tolerance=0.02,
        mechanism_pass=rms(actual - predicted) / rms(actual) <= 0.02,
        extension_sha=sha("extension.md"),
    )
    print(json.dumps(result, indent=2))
    (D / "mechanism.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
