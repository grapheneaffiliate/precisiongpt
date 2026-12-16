"""Frozen cross-model mechanism test. See extension.md. No search on Qwen3."""

import gc
import hashlib
import json
import time

import numpy as np
import pyarrow.parquet as pq
import torch as t
import transformers
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

import model as M
from artifact import sha, table_bytes
from evaluate import D, output
from heads import TableFactory, covariance
from qwen_fetch import main as fetchq
from qwen_fetch import rev

OUT = D / "transfer"
OUT.mkdir(exist_ok=True)
EXT = sha("extension.md")


def chunks(split, offset):
    enc = Tokenizer.from_file("qwen/tokenizer.json")
    texts = pq.read_table("inputs/" + split + ".parquet")["text"].to_pylist()
    tokens = enc.encode("\n\n".join(texts), add_special_tokens=False).ids
    z = np.asarray(tokens[: len(tokens) // 65 * 65], dtype=np.int64).reshape(-1, 65)
    ix = np.random.default_rng(7204).permutation(len(z))[offset : offset + 64]
    assert len(ix) == 64
    return t.tensor(z[ix, :64]), t.tensor(z[ix, 1:][:, 7::8]), ix.tolist()


def hidden(model, emb):
    return model.model(inputs_embeds=emb, use_cache=False).last_hidden_state


def fit(model):
    rows, _, ids = chunks("validation", 400)
    h = t.cat([hidden(model, model.model.embed_tokens(b)) for b in rows.split(4)])
    assert h.shape == (64, 64, 1024)
    return covariance(h, 1e-4), ids


def digest(tab):
    arrays = (
        [tab.buf] if isinstance(tab, M.Packed) else [tab.Z.buf, tab.mu, tab.A, tab.B, tab.D]
    )
    g = hashlib.sha256()
    for x in arrays:
        g.update(memoryview(x.contiguous().numpy()))
    return g.hexdigest()


def suite(model, C):
    W = model.lm_head.weight
    f = TableFactory(W, 15, True)
    a, b = f.bases(C, "oblique", 8)
    p = f.make(a, b)
    s = f.make(a, b, True)
    a, b = f.bases(C, "coord", 8)
    coord = f.make(a, b)
    a, b = f.bases(C, "coord", 0)
    center = f.make(a, b)
    assert table_bytes(p) == table_bytes(s) and t.equal(p.A, s.A) and t.equal(p.B, s.B)
    del f
    return {
        "projected": p,
        "swap": s,
        "coord": coord,
        "center": center,
        "plain": M.Packed.make(15, W),
        "plain8": M.Packed.make(8, W),
    }


def score(ref, shared, assembled, target):
    idx = ref.argmax(-1)
    top = assembled.argmax(-1)
    q = assembled.double().log_softmax(-1)
    nll = -q.gather(-1, target[:, :, None]).squeeze(-1).mean(1)
    a = M.kl(ref, shared).mean(1)
    b = M.kl(ref, assembled).mean(1)
    return [
        (
            float(a[i]),
            float(b[i]),
            float(nll[i]),
            int((top[i] == target[i]).sum()),
            int((top[i] == idx[i]).sum()),
        )
        for i in range(len(target))
    ]


def main():
    fetchq()
    tic = time.perf_counter()
    model = Qwen3ForCausalLM.from_pretrained(
        "qwen",
        local_files_only=True,
        torch_dtype=t.float32,
        attn_implementation="eager",
        trust_remote_code=False,
    ).eval()
    assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert all(p.dtype == t.float32 for p in model.parameters())
    print("Loaded Qwen3", sum(v.numel() for v in model.parameters()), flush=True)
    C, fit_ids = fit(model)
    print("Fitted", len(fit_ids), "elapsed", round(time.perf_counter() - tic), flush=True)
    arms = suite(model, C)
    gc.collect()
    inp, y, ix = chunks("test", 1400)
    W = model.lm_head.weight
    meta = dict(
        description="One packed tied Qwen3 table in a shared original FP32 transformer. Table byte accounting excludes unchanged body and container-wide headers.",
        checkpoint=rev,
        numel=sum(v.numel() for v in model.parameters()),
        vocab=list(W.shape),
        threads=M.THREADS,
        transformers=transformers.__version__,
        torch=t.__version__,
        extension_sha256=EXT,
        fit=fit_ids,
        test=ix,
        raw_bytes=table_bytes(W),
        variants={
            k: {"bytes": table_bytes(v), "factor_digest": digest(v)} for k, v in arms.items()
        },
    )
    (OUT / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        "Frozen",
        [(k, table_bytes(tab)) for k, tab in arms.items()],
        "elapsed",
        round(time.perf_counter() - tic),
        flush=True,
    )
    states = []
    z = []
    for b in inp.split(4):
        u = hidden(model, model.model.embed_tokens(b))[:, 7::8].contiguous()
        states.append(u)
        z.append(model.lm_head(u))
    # Check the inputs_embeds route against the model's own normal path.
    check = model(input_ids=inp[:4], use_cache=False, logits_to_keep=t.arange(7, 64, 8)).logits
    if not t.allclose(check, z[0], atol=1e-4, rtol=1e-4):
        raise ValueError("Hidden-state check failed")
    x = t.cat(states)
    del states
    print(
        "Reference cached",
        "shape",
        x.shape,
        "elapsed",
        round(time.perf_counter() - tic),
        flush=True,
    )
    for name, tab in [("teacher", None), *arms.items()]:
        file = OUT / (name + ".csv")
        records = []
        for i, b in enumerate(inp.split(4)):
            sl = slice(4 * i, 4 * (i + 1))
            if tab is None:
                current = base = z[i]
            else:
                base = tab(x[sl])
                h = hidden(model, tab.lookup(b))[:, 7::8].contiguous()
                current = tab(h)
            vals = score(z[i], base, current, y[sl])
            records.extend([(idx, *vv, EXT) for idx, vv in zip(ix[sl], vals, strict=True)])
        assert len(records) == 64 and np.isfinite([v[1:4] for v in records]).all()
        output(
            file,
            [
                "window_id",
                "head_only_kl",
                "KL_nats",
                "NLL_nats",
                "top1_count",
                "agreement_count",
                "extension_sha256",
            ],
            records,
        )
        print(
            name,
            "head KL %.7f full KL %.7f" % tuple(np.mean([v[1:3] for v in records], axis=0)),
            "elapsed",
            round(time.perf_counter() - tic),
            flush=True,
        )


if __name__ == "__main__":
    main()
