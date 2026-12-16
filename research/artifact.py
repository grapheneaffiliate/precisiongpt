"""Portable little-endian GPT-2 small CPU artifact. One physical tied matrix.
No external dense shadow is serialized or used by the loader. Use files from
trusted sources, verify a hash and then run the inference test."""

import hashlib
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch as t

from heads import TiedTable
from model import KEYS, PROJ, G, H, Packed, lib

if sys.byteorder != "little":
    raise RuntimeError("This artifact uses little-endian data")
SIDE = struct.Struct("<8sIIII40x")
assert SIDE.size == 64
TABLE = "wte.weight"


def expected():
    s = {
        TABLE: (50257, 768),
        "wpe.weight": (1024, 768),
        "ln_f.weight": (768,),
        "ln_f.bias": (768,),
    }
    for i in range(12):
        for k in ("ln_1", "ln_2"):
            for v in ("weight", "bias"):
                s[f"h.{i}.{k}.{v}"] = (768,)
        for k, x, y in zip(KEYS, (2304, 768, 3072, 768), (768, 768, 768, 3072)):
            s[f"h.{i}.{k}.weight"] = (x, y)
            s[f"h.{i}.{k}.bias"] = (x,)
    assert len(s) == 148
    return s


S = expected()


def aligned(n):
    return n + (-n) % 64


def fixed_bytes():
    return 64 * (len(S) + 1) + sum(
        aligned(int(np.prod(v)) * 4) for k, v in S.items() if k not in PROJ and k != TABLE
    )


def table_bytes(table):
    if isinstance(table, t.Tensor):
        return aligned(4 * table.numel())
    if isinstance(table, Packed):
        return aligned(table.buf.numel())
    k, r, v = table.Z.k, table.r, table.Z.m
    axes = k * r * (1 if t.equal(table.A, table.B) else 2)
    return aligned(table.Z.buf.numel()) + 64 + aligned(4 * (k + axes + v * r))


def size_of(model):
    return fixed_bytes() + table_bytes(model[TABLE]) + sum(table_bytes(model[k]) for k in PROJ)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(w, f):
    if set(w) != set(S):
        raise ValueError("Unexpected GPT-2 tensor names")
    tab = w[TABLE]
    side = isinstance(tab, TiedTable)
    f.write(G.pack(b"G2TBL002" if side else b"GPT2CPU1", len(w), 2 if side else 1))
    for key, x in sorted(w.items()):
        if isinstance(x, TiedTable):
            x = x.Z
        if isinstance(x, Packed):
            if (x.m, x.k) != S[key] or (key != TABLE and key not in PROJ):
                raise ValueError("Invalid packed shape")
            b, m, k, y = x.b, x.m, x.k, x.buf
        else:
            if x.dtype != t.float32 or tuple(x.shape) != S[key]:
                raise ValueError("Invalid tensor")
            b, m, k, y = 0, x.size(0), x.size(1) if x.ndim == 2 else 0, x.contiguous()
        n = y.numel() * y.element_size()
        f.write(H.pack(key.encode(), b, m, k, 0, n))
        y.numpy().tofile(f)
        f.write(bytes(-n % 64))
    if side:
        same = t.equal(tab.A, tab.B)
        f.write(SIDE.pack(b"TIEDPROJ", tab.r, int(same), int(tab.post), 1))
        for u in [tab.mu, tab.A] + ([] if same else [tab.B]) + [tab.D]:
            u.numpy().tofile(f)
        f.write(bytes(-f.tell() % 64))
    if f.tell() != size_of(w):
        raise ArithmeticError("Serialized size disagrees with bill")
    return f.tell()


def save(w, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="packed-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            n = _write(w, f)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return n


def load(path):
    with open(path, "rb") as f:
        total = os.fstat(f.fileno()).st_size
        magic, n, version = G.unpack(f.read(64))
        if n != 148 or (magic, version) not in [(b"GPT2CPU1", 1), (b"G2TBL002", 2)]:
            raise ValueError("Unknown model header")
        w = {}
        for _ in range(n):
            name, b, m, k, spare, size = H.unpack(f.read(64))
            key = name.rstrip(b"\0").decode("ascii")
            if spare != 0 or key in w or S.get(key) != ((m, k) if k else (m,)):
                raise ValueError("Unexpected or duplicate tensor header")
            if b and (key != TABLE and key not in PROJ or b not in (3, 4, 5, 6, 8, 14, 15)):
                raise ValueError("Unknown packed format or unit")
            expected = m * lib.bytes_per_row(b, k) if b else 4 * m * (k or 1)
            if size != expected or f.tell() + size > total:
                raise ValueError("Malformed tensor size")
            x = t.from_numpy(np.fromfile(f, np.uint8, count=size))
            if x.numel() != size:
                raise ValueError("Short payload")
            if f.read(-size % 64) != bytes(-size % 64):
                raise ValueError("Invalid padding")
            w[key] = Packed(b, m, k, x) if b else x.view(t.float32).reshape(S[key])
        if version == 2:
            tag, r, same, post, version = SIDE.unpack(f.read(64))
            if (
                tag != b"TIEDPROJ"
                or r > 768
                or same > 1
                or post > 1
                or version != 1
                or not isinstance(w[TABLE], Packed)
            ):
                raise ValueError("Unknown projection header")

            def get(*shape):
                n = int(np.prod(shape))
                if 4 * n + f.tell() > total:
                    raise ValueError("Incomplete projection")
                return t.from_numpy(np.fromfile(f, np.float32, count=n)).reshape(*shape)

            mu = get(768)
            A = get(768, r)
            B = A if same else get(768, r)
            D = get(50257, r)
            w[TABLE] = TiedTable(w[TABLE], A, B, D, mu, post)
            pad = (-f.tell()) % 64
            if f.read(pad) != bytes(pad):
                raise ValueError("Missing padding")
        if f.read(1) or size_of(w) != total:
            raise ValueError("Size mismatch")
    return w
