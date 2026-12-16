# PrecisionGPT

**A 92.4 MB GPT-2 CPU model, a discrete bit allocator and three mathematical studies of mixed precision.** Explore when additional precision helps, where continuous recommendations fail, and how moving a correction across rounding changes an actual implementation.

[Project website](https://grapheneaffiliate.github.io/precisiongpt/) · [Experiment paper](docs/files/optimizer-results.pdf) · [All 44 pages of mathematics](docs/math/complete.pdf) · [Release downloads](https://github.com/grapheneaffiliate/precisiongpt/releases/tag/v1.0.0) · [Reproduction guide](research/README.md)

## Try it

Download the [Windows x64](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/heads/master/docs/files/PrecisionGPT-Windows-x64.zip) or [Linux x64](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/heads/master/docs/files/PrecisionGPT-Linux-x64.zip) release and extract the entire archive. Keep the executable, model.bin and tokens.bin together. Both builds target Haswell-class x86-64 processors with AVX2, FMA and F16C. On Windows open PrecisionGPT.exe. On Linux run **./PrecisionGPT**. The program completes text offline. It does not need an account or a GPU.

These unsigned research builds include source and [checksums](docs/files/hashes.txt). Windows tests used Wine on Linux. If your machine blocks a binary, keep its protections enabled and use the [build instructions](research/README.md). GPT-2 is an older completion model and can produce inaccurate, repetitive or offensive text.

## What was measured

A centered, tied vocabulary table preserves eight learned directions before activation rounding. The same-byte control stores the equivalent low-rank correction after rounding. On 128 WikiText-2 test windows, mean teacher KL fell from **0.34745 to 0.01021 nats**. Versus the stronger tuned coordinate baseline the reduction was **9.24%**, with a paired 95% interval of 7.21% to 11.27%.

| Research implementation | Model bytes | Teacher KL | Perplexity | Exact last words / 1,024 |
|---|---:|---:|---:|---:|
| Original FP32 | 497,768,768 | 0 | 87.94 | 308 |
| Uniform Q4_K body with Q8_0 vocabulary | 92,426,112 | 0.07967 | 95.81 | 260 |
| Tuned coordinate protection | 92,353,024 | 0.01125 | 88.76 | 309 |
| Protected subspace | 92,422,912 | 0.01021 | 88.85 | 306 |
| Same-map change of order | 92,422,912 | 0.34745 | 127.57 | 162 |

The tuned control had slightly better last-word accuracy and perplexity. A separate native Linux benchmark reported **112.5 cached tokens/s** and **68.2 generated tokens/s including prefill** on an AMD EPYC 9V74 virtual machine. The tuned coordinate model reached 117.4 and 71.1 respectively. These figures use 24 matched prompts, four threads, batch one, 64 inputs and 32 outputs. Model loading and tokenization are excluded. The paired interval did not establish a speed advantage over this control.

**No package energy counter was available.** Stored bytes, traffic, elapsed time and joules are distinct. [Timing protocol](research/timing_protocol.md) · [Raw results](research/results) · [Machine-readable report](research/results/report.json)

## Check the algorithm with Python

The byte-constrained selector requires only Python 3.10 or later. From the repository root run

    cd research
    python optimizer.py results/ledger.csv --bytes 92426112 --fixed 3640640 --risk 0.5 --tail wte.weight --out allocation.json
    python test_solver.py
    python check_certificate.py

The returned map should occupy **92,422,912 bytes**. The frontier search is exact on its calibrated additive loss table. Full-model quality needs an independent test.

A separate 24-switch Q8_0 experiment certified a unique optimum among 16,777,216 schedules on 64 frozen positions. The search needed four loss scores including the reference. Matrix construction and independent verification required additional work. The fitted mask increased KL on separate text, so the shipped Q5_K model uses the simpler all-before policy. See the [proof](research/PROOF.md) and the [independent interval verifier and numerical panel](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/heads/master/docs/files/GPT2-schedule-proof.zip).

## Three mathematical papers

Explore the interactive studies on GitHub Pages. Each includes an experiment, its manuscript, verification data and a downloadable share image.

- [One equation for mixed precision](https://grapheneaffiliate.github.io/precisiongpt/allocation/) · [Standalone site](https://precisiongpt-allocation.sweet-grove-9106.chatgpt.site/)
- [Which blocks should split?](https://grapheneaffiliate.github.io/precisiongpt/selection/) · [Standalone site](https://precisiongpt-one-price.sweet-grove-9106.chatgpt.site/)
- [When does the best split change?](https://grapheneaffiliate.github.io/precisiongpt/reversals/) · [Standalone site](https://precisiongpt-reversals.sweet-grove-9106.chatgpt.site/)

| Research question | Manuscript | Key qualification |
|---|---|---|
| How many bits does each group need? | [One equation for mixed precision](docs/math/reference.pdf) | A variational identity for continuous, separable distortion |
| Which blocks should get independent widths? | [One fixed price](docs/math/one-price.pdf) | A positive separation certifies the selection. Some instances remain undecided |
| Can the best split change as the budget grows? | [Ranking reversals](docs/math/crossings.pdf) | Three reversals can occur between two pairs under the quadratic law |

[One-page formula](docs/math/formula-sheet.pdf) · [Complete mathematical sources and checks](docs/math/math-source.zip)

## Attribution and limits

The software uses the [OpenAI GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2) and GGML. See [upstream licenses and model card](research/licenses). The articles discuss related research and specify which claims are mathematical or empirical. This AI-assisted research prototype is open to independent review. No energy, accuracy, priority or world record is claimed.

