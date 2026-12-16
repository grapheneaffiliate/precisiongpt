# PrecisionGPT

**Can a four-bit model get closer to its teacher without growing?** We spent one byte on a pattern of 32 rounding offsets. Four quadratic Walsh bases give a sharp mathematical guarantee for local losses. A separate GPT-2 experiment measured the change in full output probabilities.

[Interactive study](https://grapheneaffiliate.github.io/precisiongpt/packed/) · [1.1 release](https://github.com/grapheneaffiliate/precisiongpt/releases/tag/v1.1.0) · [Reproduction guide](research/v11/README.md) · [Checksums](downloads/SHA256SUMS.txt)

## One byte for 32 rounding decisions

[Full proof · 3600 × 5400 JPG](docs/PrecisionGPT-Full-Proof.jpg) · [Social graphic](docs/PrecisionGPT-Theorem.jpg) · [Paper](docs/packed/field.pdf) · [Geometry check](research/v11/field/geometry.py) · [All five comparisons](research/v11/field/)

For a fixed scale and additive costs, the best of 256 patterns recovers **at least one quarter** of the potential improvement from independent rounding offsets over a fair random choice. No set of four quadratic Walsh bases guarantees more in the worst case. The [direct proof](research/v11/field/geometry.md) uses the geometry of 16 points. A separate [integer proof](research/v11/field/theorem.md) checks 1,413 witnesses.

We compared six compressed GPT-2 small models on 256 new English C4 documents. All six files occupy **205,805,888 bytes each**. The 48 projection matrices use 4.5 stored bits per weight including metadata. The tied vocabulary stays at FP32. Lower mean forward KL means closer next-token probabilities to the uncompressed model.

| Model | KL, nats per prediction | Reduction with four bases |
|---|---:|---:|
| Stock Q4_0 | 0.065621 | 73.25% |
| Previous four-matrix fit | 0.020468 | **14.24%** |
| Same encoder with one basis | 0.019079 | **8.00%** |
| Four Walsh bases | **0.017552** | — |

The adjusted 95% intervals for the last two reductions were 10.57–17.46% and 4.59–10.91%. All five prespecified comparisons passed. On the 16,384 positions the new model got 5,166 next tokens right, seven fewer than the previous four-matrix fit. The improvement concerns distribution fidelity. There is no claim of better task accuracy, lower energy or a world record.

## Follow-up on correlated rounding

[Read the sharp 3/16 proof and the new experiments](research/rows-first/README.md) · [Normalized KL for tree outputs](research/rows-first/TREE.md) · [Run the group selector](research/rows-first/selector.py)

With one shared byte per column, the code recovers at least **3/16 of the possible gain over fair random bits** for arbitrary losses that add across 32 rows. A separate flat-softmax experiment reduced held-out KL by **3.39%** against the best single fit at the same output-head size. The selector used ordinary candidates. A matched test did not establish an advantage from protecting six rows. Next-token hits fell from 335 to 333 on 1,024 contexts. The experiment retains the original input table and adds a separate output head. Whole-model savings remain untested.

## Try the software

For the models in this graphic, extract the [Field kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Field.zip). Use Python 3.11+ to run **python recover.py --download field** from that folder. It verifies the pinned GPT-2 source and restores the shared vocabulary. Use the executables in that kit for the new format. The [instructions](research/v11/field/START-HERE.txt) include an offline option and the one-basis control. The published scores use the CPU research engine. The desktop programs passed a short generation check on Linux and under Wine.

### Measure the four-basis model on one PC

[Download Field Meter 1](https://github.com/grapheneaffiliate/precisiongpt/archive/refs/tags/field-meter-v1.zip) · [Quick start and optional Claude Code setup](field-meter/README.md). The self-contained kit includes both equal-size GPT-2 models, a CPU test and an offline results page. **Q** checks the machine and forecasts runtime. **E** combines timing with longer windows for a separate HWiNFO package-power log. The Windows binary was checked under Wine on Linux. Physical energy savings remain unverified.

### A separate compact model

Extract the [Windows and Linux x64 ZIP](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-CPU-x64.zip). It includes both programs, a tokenizer, C++ source, notices and the complete **92,422,912-byte** model. On Windows open PrecisionGPT.exe. On Linux run ./PrecisionGPT-Linux. Use a Haswell-compatible CPU with AVX2, FMA, F16C, BMI1/2, LZCNT and POPCNT. The builds are unsigned. Windows validation ran under Wine on Linux. GPT-2 is a 2019 completion model that can produce inaccurate or offensive text.

The compact model lowered KL by **33.99%** relative to version 1.0 on its own equal-byte study. The full-size comparison below uses a different vocabulary representation and a separate test sample.

For a paired timing or CPU package energy test, get the [optional Meter kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Meter.zip). Read its [setup and hardware limits](research/v11/portable/START-HERE.txt) before using it.

## How much did mixed precision add on earlier panels?

Hold each entire file at **205,805,888 bytes**. Use a single full-precision tied vocabulary, 48 projections at 4.5 stored bits per weight including metadata, the same tokenizer, CPU path and 256 held-out WikiText-2 windows. Lower KL means closer next-token probabilities to the FP32 teacher.

| Measured model | KL in nats per prediction | What changed |
|---|---:|---|
| Stock Q4_0 | 0.067174 | Uniform reference |
| Tuned Q4_0 | 0.018778 | Fit the existing codes, scales and biases |
| Paired model | 0.018738 | Allow two groups to exchange a bit |
| Tuned affine Q4_K | 0.016542 | Fit an affine grid |
| Row selection | 0.016105 | Choose a format for each output row |

The paired model beat stock on all 256 windows, a **72.11%** reduction. Tuning alone explains nearly the entire gain. Row selection beat the stronger affine control by 2.64% after adjustment. Its comparison with matrix selection was inconclusive on this panel. The last-word task gave 166 of 545 correct for row selection and 155 for stock, an inconclusive difference.

On another panel a later policy mixed just **4 of 48 matrices**. On 512 additional C4 documents it beat the original row and matrix selectors by 1.86% and 1.98% respectively after adjustment. Its comparison with the tuned affine parent remained inconclusive, so the four-control confirmation failed.

In a separate C4 test, the row selector passed four of six comparisons. It beat all three controls on Qwen3 and the six-mode control on GPT-2. The GPT-2 comparisons with fitted affine and matrix selection were inconclusive after adjustment, so the joint test failed. No perplexity warning fired. GPT-2 used 3,072 documents and Qwen3-0.6B used the first 1,024. See [the results](research/v11/confirmation/data/report.json).

Latency is a separate screen. The paired model missed the 5% p95 allowance. Row selection met it on the initial panel. The compact model missed it in the first trial and met it on a separate build and panel. There was no direct measurement of PrecisionGPT energy. No world record is claimed.

[Download the optional fixed-size model kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Models.zip) or [get the papers and reproduction files](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Study.zip). The first kit uses Python and a pinned GPT-2 source to reconstruct full model files. The CPU ZIP above works offline on its own.

## A separate result on prediction storage

Saving every output probability takes a different budget from saving model weights. At exactly 16 header bytes plus one byte per possible token, the PGR4 encoder lowered mean KL relative to PGR2 by 36.46% on GPT-2 and 38.47% on Qwen3-0.6B across 32 fresh records each. [Explore the limits](https://grapheneaffiliate.github.io/precisiongpt/packed/rate.html), [try the small codec](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Codec.zip) or [download all 64 rate certificates](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Rates.zip).

## Read or challenge the nine papers

1. [When does splitting a quantizer have diminishing returns?](docs/packed/splitting.pdf) A necessary and sufficient condition over smooth curve families, a four-variable counterexample and a convergent update for unequal exponents.
2. [What can four bits buy at the same file size?](docs/packed/packed.pdf) An exact integer search certificate, reversible tags inside packed scale fields, matched controls and the cases that failed.
3. [Which rows changed the answer?](docs/packed/secants.pdf) Exact finite-change accounting and a sharp bound under two constraints. A distribution on three outcomes attains the bound. The paper also tests the difference between explaining a past change and choosing a future one.
4. [What does normalization do to centered perturbations?](docs/packed/matrix.pdf) The small-error behavior for a fixed matrix, for commuting perturbations and for unrestricted matrix size and spectrum.
5. [Can one byte beat every 256-value table?](docs/packed/cache.pdf) A finite comparison with an entire class of prediction caches, including a counterexample to universal superiority.
6. [Can normalized rounding preserve the mean?](docs/packed/phase.pdf) A sharp log-grid formula, its connection to channel capacity and an integer implementation.
7. [What does it cost to put the probabilities back?](docs/packed/orbit.pdf) A storage bound for arbitrary prefix codes with a uniformly shuffled list. The [original experiment](research/v11/orbit/protocol.txt) and [integer range correction](research/v11/orbit/amendment.md) cover 64 fresh records.
8. [The cost of assuming independence](docs/packed/cost.pdf) Matching upper and lower bounds on the worst discrepancy per entry between independent draws and a randomly permuted list. The order is $\min\{1,(n^2D)^{-1/3}\}$ for a total KL target $0<D\le0.01$ nats and $n\ge32768$.
9. [One byte for 32 rounding decisions](docs/packed/field.pdf) The sharp one-quarter guarantee for real loss differences, exact witnesses, a matching obstruction and a locked test against five controls.

To replay the published analyses with Python and NumPy, run the following commands from this repository.

~~~sh
cd research/v11
python recheck.py
~~~

For the complete upstream models, experimental paths, controls and caveats, see the [versioned guide](research/v11/README.md). The project documents candidate contributions and prior work. The proofs and statistics remain open to independent checks.

---

## Version 1.0 archive

The original software, timings, tests and papers follow. Their results refer to that earlier build and its own panels.


[Project website](https://grapheneaffiliate.github.io/precisiongpt/) · [Experiment paper](docs/files/optimizer-results.pdf) · [All 44 pages of mathematics](docs/math/complete.pdf) · [Release downloads](https://github.com/grapheneaffiliate/precisiongpt/releases/tag/v1.0.0) · [Reproduction guide](research/README.md)

### Try the original version

Download the [Windows x64](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.0.0/docs/files/PrecisionGPT-Windows-x64.zip) or [Linux x64](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.0.0/docs/files/PrecisionGPT-Linux-x64.zip) release and extract the entire archive. Keep the executable, model.bin and tokens.bin together. Both builds target Haswell-class x86-64 processors with AVX2, FMA and F16C. On Windows open PrecisionGPT.exe. On Linux run **./PrecisionGPT**. The program completes text offline. It does not need an account or a GPU.

These unsigned research builds include source and [checksums](docs/files/hashes.txt). Windows tests used Wine on Linux. If your machine blocks a binary, keep its protections enabled and use the [build instructions](research/README.md). GPT-2 is an older completion model and can produce inaccurate, repetitive or offensive text.

### What was measured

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

### Check the algorithm with Python

The byte-constrained selector requires only Python 3.10 or later. From the repository root run

    cd research
    python optimizer.py results/ledger.csv --bytes 92426112 --fixed 3640640 --risk 0.5 --tail wte.weight --out allocation.json
    python test_solver.py
    python check_certificate.py

The returned map should occupy **92,422,912 bytes**. The frontier search is exact on its calibrated additive loss table. Full-model quality needs an independent test.

A separate 24-switch Q8_0 experiment certified a unique optimum among 16,777,216 schedules on 64 frozen positions. The search needed four loss scores including the reference. Matrix construction and independent verification required additional work. The fitted mask increased KL on separate text, so the shipped Q5_K model uses the simpler all-before policy. See the [proof](research/PROOF.md) and the [independent interval verifier and numerical panel](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.0.0/docs/files/GPT2-schedule-proof.zip).

### Three mathematical papers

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

### Attribution and limits

The software uses the [OpenAI GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2) and GGML. See [upstream licenses and model card](research/licenses). The articles discuss related research and specify which claims are mathematical or empirical. This AI-assisted research prototype is open to independent review. No energy, accuracy, priority or world record is claimed.

