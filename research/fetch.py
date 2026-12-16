"""Fetch public resources by immutable version, with local SHA-256 validation."""

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

GPT = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/"
WT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
LM = "https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/data/lambada_test.jsonl"
GG = "https://files.pythonhosted.org/packages/e4/b4/c8cd17629ced0b9644a71d399a91145aedef109c0333443bef015e45b704/llama_cpp_python-0.3.16.tar.gz"
files = {
    "config.json": (
        GPT + "config.json",
        "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    ),
    "tokenizer.json": (
        GPT + "tokenizer.json",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    "model.safetensors": (
        GPT + "model.safetensors",
        "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    ),
    "validation.parquet": (
        WT + "validation-00000-of-00001.parquet",
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    ),
    "test.parquet": (
        WT + "test-00000-of-00001.parquet",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
    "lambada_test.jsonl": (
        LM,
        "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    ),
    "llama.tar.gz": (GG, "34ed0f9bd9431af045bb63d9324ae620ad0536653740e9bb163a2e1fcb973be6"),
}


def verify(p, digest):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {p}")


def main():
    Path("inputs").mkdir(exist_ok=True)
    for fname, (url, expected) in files.items():
        p = Path("inputs") / fname
        if not p.exists():
            temp = p.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=120) as stream, temp.open("wb") as f:
                shutil.copyfileobj(stream, f, 1 << 20)
            verify(temp, expected)
            temp.rename(p)
        verify(p, expected)
        print("verified", p)
    vendor = Path("vendor")
    if not (vendor / "ggml/CMakeLists.txt").exists():
        prefix = "llama_cpp_python-0.3.16/vendor/llama.cpp/"
        with tarfile.open("inputs/llama.tar.gz", "r:gz") as a:
            for m in a:
                if m.name.startswith(prefix + "ggml/") and m.isfile():
                    m.name = m.name.removeprefix(prefix)
                    a.extract(m, path=vendor, filter="data")


if __name__ == "__main__":
    main()
