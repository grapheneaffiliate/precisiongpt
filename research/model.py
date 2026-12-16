"""Small CPU testbed with GPT-2, FP32 residual stream and real GGML dot kernels."""

import ctypes as ct
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

THREADS = int(os.getenv("PILOT_THREADS", "4"))
if not __debug__:
    raise RuntimeError("Assertions are required")
if not 1 <= THREADS <= 256:
    raise ValueError("Invalid thread count")
t.set_num_threads(THREADS)
t.set_num_interop_threads(1)
t.set_grad_enabled(False)
lib = ct.CDLL(str(Path(__file__).resolve().parent / "cpu/libpacked.so"))
I, P = ct.c_int, ct.c_void_p
for name, sig, rest in [
    ("ready", [I], I),
    ("bytes_per_row", [I, I], I),
    ("encode_weight", [I, I, I, P, P], I),
    ("encode_weight_weighted", [I, I, I, P, P, P], I),
    ("decode_weight", [I, I, I, P, P], None),
    ("gather_packed", [I, I, I, I, P, P, P], I),
    ("mul_packed", [I, I, I, I, P, P, P, I], None),
]:
    fn = getattr(lib, name)
    fn.argtypes = sig
    fn.restype = rest
for b in (3, 4, 5, 6, 8, 14, 15):
    if not lib.ready(b):
        raise RuntimeError(f"No packed kernel for {b}")
    assert (
        lib.bytes_per_row(b, 256)
        == {3: 110, 4: 144, 5: 176, 6: 210, 8: 272, 14: 144, 15: 176}[b]
    )
KEYS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
PROJ = {f"h.{i}.{k}.weight": i for i in range(12) for k in KEYS}
FP = "0" * 12
U4 = "4" * 12


def tok():
    return Tokenizer.from_file("inputs/tokenizer.json")


def panels(split, n, offset=0, length=64, seed=72):
    """Deterministic nonoverlapping contexts, shuffled within each split."""
    import pyarrow.parquet as pq

    lines = pq.read_table("inputs/" + split + ".parquet")["text"].to_pylist()
    ids = tok().encode("\n\n".join(lines), add_special_tokens=False).ids
    raw = np.asarray(ids[: (len(ids) // (length + 1)) * (length + 1)], dtype=np.int64).reshape(
        -1, length + 1
    )
    idx = np.random.default_rng(seed).permutation(len(raw))[offset : offset + n]
    assert len(idx) == n
    return t.tensor(raw[idx, :length]), t.tensor(raw[idx, 1:]), idx.tolist()


def tasks(n=512, seed=72, offset=0):
    items = [json.loads(row)["text"] for row in open("inputs/lambada_test.jsonl")]
    enc = tok()
    ix = np.random.default_rng(seed).permutation(len(items))[offset : offset + n]
    assert len(ix) == n
    for i in ix:
        context, word = items[i].rsplit(" ", 1)
        left = enc.encode(context, add_special_tokens=False).ids
        right = enc.encode(" " + word, add_special_tokens=False).ids
        assert left + right == enc.encode(items[i], add_special_tokens=False).ids
        assert left and right and len(left) + len(right) <= 1024
        yield int(i), t.tensor([left + right[:-1]]), t.tensor(right)


class Packed:
    def __init__(self, b, m, k, buf):
        self.b, self.m, self.k, self.buf = b, m, k, buf
        size = lib.bytes_per_row(b, k)
        assert b in (3, 4, 5, 6, 8, 14, 15) and k > 0 and size > 0 and m > 0
        assert (
            buf.dtype == t.uint8
            and buf.is_contiguous()
            and buf.numel() == m * size
            and buf.device.type == "cpu"
        )

    @classmethod
    def make(cls, b, w, importance=None):
        m, k = w.shape
        size = lib.bytes_per_row(b, k)
        assert (
            size > 0 and w.dtype == t.float32 and w.is_contiguous() and w.device.type == "cpu"
        )
        buf = t.empty(m * size, dtype=t.uint8)
        if importance is None:
            ok = lib.encode_weight(b, m, k, w.data_ptr(), buf.data_ptr())
        else:
            if b not in (3, 14, 15, 6, 4, 5):
                raise ValueError("Unexpected weighted format")
            imp = importance.contiguous()
            if (
                imp.shape != (k,)
                or imp.dtype != t.float32
                or imp.device.type != "cpu"
                or not t.isfinite(imp).all()
                or not (imp > 0).all()
            ):
                raise ValueError("Invalid activation statistics")
            ok = lib.encode_weight_weighted(
                b, m, k, w.data_ptr(), buf.data_ptr(), imp.data_ptr()
            )
        if not ok:
            raise RuntimeError("packing failed")
        return cls(b, m, k, buf)

    def dequant(self):
        w = t.empty((self.m, self.k), dtype=t.float32)
        lib.decode_weight(self.b, self.m, self.k, self.buf.data_ptr(), w.data_ptr())
        return w

    def lookup(self, ids):
        if ids.dtype != t.long or ids.device.type != "cpu" or not 0 < ids.numel() < 2**30:
            raise ValueError("Need CPU int64 indices")
        ids = ids.contiguous()
        out = t.empty((*ids.shape, self.k), dtype=t.float32)
        ok = lib.gather_packed(
            self.b,
            self.m,
            self.k,
            ids.numel(),
            self.buf.data_ptr(),
            ids.data_ptr(),
            out.data_ptr(),
        )
        if not ok:
            raise IndexError("Token index out of range")
        return out

    def __call__(self, x):
        assert x.shape[-1] == self.k and x.dtype == t.float32 and x.device.type == "cpu"
        x = x.contiguous()
        y = t.empty((*x.shape[:-1], self.m), dtype=t.float32)
        lib.mul_packed(
            self.b,
            self.m,
            self.k,
            x.numel() // self.k,
            self.buf.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            THREADS,
        )
        return y


def reference():
    raw = load_file("inputs/model.safetensors")
    w = {
        k: (v.T.contiguous() if k in PROJ else v)
        for k, v in raw.items()
        if not k.endswith(".attn.bias")
    }
    assert len(w) == 148 and sum(v.numel() for v in w.values()) == 124439808
    assert all(v.dtype == t.float32 for v in w.values())
    return w


def bank(w):
    return {b: {name: Packed.make(b, w[name]) for name in PROJ} for b in (3, 4, 5)}


def use(w, packs, config):
    assert len(config) == 12 and set(config) <= set("0345")
    return {**w, **{k: packs[int(config[i])][k] for k, i in PROJ.items() if config[i] != "0"}}


def block(h, w, i, cache=None, observer=None):
    base = f"h.{i}."

    def ln(x, n):
        return F.layer_norm(x, (768,), w[base + n + ".weight"], w[base + n + ".bias"], 1e-5)

    def proj(x, n):
        if observer is not None:
            observer(base + n + ".weight", x)
        a = w[base + n + ".weight"]
        b = w[base + n + ".bias"]
        return a(x) + b if isinstance(a, Packed) else F.linear(x, a, b)

    b, s, _ = h.shape
    q, k, v = (
        v.reshape(b, s, 12, 64).transpose(1, 2)
        for v in proj(ln(h, "ln_1"), KEYS[0]).chunk(3, dim=-1)
    )
    if cache is not None:
        if cache[i] is not None:
            assert s == 1
            k = t.cat((cache[i][0], k), dim=2)
            v = t.cat((cache[i][1], v), dim=2)
        cache[i] = (k, v)
    a = q @ k.transpose(-2, -1) / 8.0
    if s > 1:
        a = a.masked_fill(t.ones((s, s), dtype=t.bool).triu(1), float("-inf"))
    c = (a.softmax(-1) @ v).transpose(1, 2).contiguous().reshape(b, s, 768)
    u = h + proj(c, KEYS[1])
    z = proj(ln(u, "ln_2"), KEYS[2])
    z = 0.5 * z * (1 + t.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z.pow(3))))
    return u + proj(z, KEYS[3])


def start(ids, w, pos=0):
    if pos < 0 or ids.ndim != 2 or ids.shape[1] + pos > 1024:
        raise ValueError("GPT-2 supports up to 1024 positions")
    tab = w["wte.weight"]
    return (tab.lookup(ids) if hasattr(tab, "lookup") else F.embedding(ids, tab)) + w[
        "wpe.weight"
    ][pos : pos + ids.shape[1]]


def finish(h, w, select):
    h = F.layer_norm(h[:, select, :], (768,), w["ln_f.weight"], w["ln_f.bias"], 1e-5)
    tab = w["wte.weight"]
    return tab(h) if callable(tab) else F.linear(h, tab)


def run(ids, w, select=slice(None), cache=None):
    pos = 0 if cache is None or cache[0] is None else cache[0][0].shape[2]
    h = start(ids, w, pos)
    for i in range(12):
        h = block(h, w, i, cache)
    return finish(h, w, select)


def prefill(ids, w):
    cache = [None] * 12
    first = run(ids, w, slice(-1, None), cache).argmax(-1)
    return first, cache


def decode(first, cache, w, n=31):
    tokens = [first]
    for _ in range(n):
        tokens.append(run(tokens[-1], w, slice(-1, None), cache).argmax(-1))
    return t.cat(tokens, dim=1)


def kl(z0, z):
    a = z0.double().log_softmax(-1)
    return (a.exp() * (a - z.double().log_softmax(-1))).sum(-1)


def fisher(z0, u):
    """For a logit tangent u, 0.5 Var_p(u)."""
    p = z0.double().softmax(-1)
    u = u.double()
    return 0.5 * (p * (u - (p * u).sum(-1, keepdim=True)).square()).sum(-1)


# A self-describing packed file. One 64 B global header and 64 B per
# tensor. All payloads padded to 64 B. FP32 embedding/output tied once.
G = struct.Struct("<8sII48x")
H = struct.Struct("<40sIIIIQ")
assert G.size == H.size == 64


def serialize(w, path):
    with open(path, "wb") as f:
        f.write(G.pack(b"GPT2CPU1", len(w), 1))
        for key, x in sorted(w.items()):
            assert len(key) < 40
            if isinstance(x, Packed):
                b, m, k, y = x.b, x.m, x.k, x.buf
            else:
                b, m, k, y = 0, x.shape[0], x.shape[1] if x.ndim == 2 else 0, x.contiguous()
            size = y.numel() * y.element_size()
            f.write(H.pack(key.encode(), b, m, k, 0, size))
            y.numpy().tofile(f)
            f.write(bytes(-size % 64))
        return f.tell()


def deserialize(path):
    w = {}
    with open(path, "rb") as f:
        magic, n, version = G.unpack(f.read(64))
        assert magic == b"GPT2CPU1" and version == 1 and n == 148
        for _ in range(n):
            name, b, m, k, _, size = H.unpack(f.read(64))
            key = name.rstrip(b"\0").decode()
            assert b in (0, 3, 4, 5, 6, 8, 14, 15) and key not in w
            assert 0 < m <= 50257 and 0 <= k <= 3072 and 0 < size <= 200_000_000
            assert size == (m * lib.bytes_per_row(b, k) if b else m * (k or 1) * 4)
            x = t.from_numpy(np.fromfile(f, np.uint8, count=size))
            assert x.numel() == size
            if b:
                w[key] = Packed(b, m, k, x)
            else:
                w[key] = x.view(t.float32).reshape((m, k) if k else (m,))
            assert f.read(-size % 64) == bytes(-size % 64)
        assert f.read() == b""
    return w
