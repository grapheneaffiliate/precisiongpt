"""Retrieve the independent Qwen3 checkpoint and fast tokenizer."""

import shutil
import urllib.request
from pathlib import Path

from fetch import verify

rev = "c1899de289a04d12100db370d81485cdf75e47ca"
base = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/" + rev + "/"
items = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
}


def main():
    out = Path("qwen")
    out.mkdir(exist_ok=True)
    for name, sha in items.items():
        p = out / name
        if not p.is_file():
            tmp = out / (name + ".part")
            with urllib.request.urlopen(base + name, timeout=180) as s, tmp.open("wb") as fp:
                shutil.copyfileobj(s, fp, 1 << 20)
            verify(tmp, sha)
            tmp.rename(p)
        verify(p, sha)
        print("verified", p, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
