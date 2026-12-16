"""Compact lossless byte vocabulary, BPE merges and Unicode ranges for the CLI."""

import json
import struct
import unicodedata
from pathlib import Path


def build(src="inputs/tokenizer.json", out="runtime/tokens.bin"):
    raw = json.loads(Path(src).read_text())["model"]
    vocab = raw["vocab"]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    conv = {chr(v): v for v in bs}
    for i, j in enumerate(x for x in range(256) if x not in bs):
        conv[chr(i + 256)] = j

    def kind(code):
        c = chr(code)
        if c.isspace() and code not in range(28, 32):
            return 3
        return {"L": 1, "N": 2}.get(unicodedata.category(c)[0], 0)

    spans = []
    for code in range(0x110000):
        k = kind(code)
        if not spans or spans[-1][1] != k:
            spans.append((code, k))
    assert len(vocab) == 50257 and len(raw["merges"]) == 50000
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<8sIII", b"GPT2BPE1", len(vocab), len(raw["merges"]), len(spans)))
        for i, (s, j) in enumerate(sorted(vocab.items(), key=lambda kv: kv[1])):
            assert i == j
            b = bytes(conv[x] for x in s)
            f.write(struct.pack("<B", len(b)) + b)
        for pair in raw["merges"]:
            l, r = pair.split(" ")
            f.write(struct.pack("<III", vocab[l], vocab[r], vocab[l + r]))
        for start, kind in spans:
            f.write(struct.pack("<IB", start, kind))
    print(out, Path(out).stat().st_size, unicodedata.unidata_version)


if __name__ == "__main__":
    build()
