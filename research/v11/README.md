# PrecisionGPT 1.1 · Quantizing neural weights and full predictions

[Interactive study](https://grapheneaffiliate.github.io/precisiongpt/packed/) · [Release and downloads](https://github.com/grapheneaffiliate/precisiongpt/releases/tag/v1.1.0) · [Continuous allocation](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/splitting.pdf) · [Packed model experiment](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/packed.pdf) · [Matrix theorem](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/matrix.pdf) · [Finite differences](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/secants.pdf) · [Table comparison](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/cache.pdf) · [Unbiased rounding](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/phase.pdf) · [Rate proof](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/orbit.pdf) · [Independence theorem](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/cost.pdf)

## Check the rounding theorem and GPT-2 result

The [ninth paper](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/field.pdf) gives a sharp worst-case guarantee for one pattern byte, 32 offsets, additive losses and fixed scale. Read [the direct proof](field/geometry.md) or the [one-page JPEG](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/docs/PrecisionGPT-Full-Proof.jpg). The [integer proof](field/theorem.md) is independent of the geometric lower bound. The first two checks need only Python. The first also checks coordinate equivalence with Harada and Suda’s 16-point code. The next two commands need NumPy. Run them on a working copy.

~~~sh
python field/geometry.py
python field/cover.py
python field/upper.py
python field/analyze.py
~~~

The four-basis model scored 0.0175523 mean forward KL over 256 new C4 documents. We measured a 14.24% reduction against the earlier four-matrix model and an 8.00% reduction against one basis. See [the five comparisons](field/README.md) and [locked protocol](field/protocol.txt). The 205,805,888-byte files each include a single FP32 vocabulary. Four bases got 5,166 of 16,384 next tokens right against 5,173 for the earlier four-matrix fit. The theorem gives a guarantee on the local additive objective only.

## Earlier controlled experiments

The initial result is a paired, frozen comparison of GPT-2 small models. Hold the complete serialized file at **205,805,888 bytes**. Measure the mean forward KL from the FP32 teacher over all 16,384 prediction positions in 256 held-out WikiText-2 windows. Stock GGML Q4_0 gave **0.067174** nats per prediction. A model that allowed a pair of groups to exchange a bit gave **0.018738** and won every window. At the same bit count a tuned, uniform Q4_0 control already gave **0.018778**. The paired option's small additional improvement was inconclusive. The original study target was a win over stock. It did not require the allocator alone to explain the win.

The [stronger comparisons](levels/data/scores.json) use a tuned affine Q4_K control, a six-mode control and a matrix-wide selector. The row selector reached 0.016105. Distinguish local reconstruction, exact discrete optimization of rounded costs, output KL, task accuracy, latency and energy. None can replace another.

In a separate C4 test, the row selector passed four of six comparisons. It beat all three controls on Qwen3 and the six-mode control on GPT-2. The GPT-2 comparisons with fitted affine and matrix selection were inconclusive after adjustment, so the joint test failed. No perplexity warning fired. GPT-2 used 3,072 documents and Qwen3-0.6B used the first 1,024. See [the results](confirmation/data/report.json).

## The storage proof

The [eighth note](paper/cost.tex) proves a worst-case comparison between the scalar independent-draw cost and the best expected length for a randomly permuted list. Use **python cost/check.py** to rerun its controls and **python cost/bounds.py 50257 0.000001** for one illustration. The supremum covers lists with arbitrary positive entries. That illustration is not a GPT-2 measurement.

The [seventh note](paper/orbit.tex) compares a PGR4 record against any prefix code for a uniformly shuffled list, at the exact packet KL upper endpoint. The [protocol](orbit/protocol.txt) and [arithmetic amendment](orbit/amendment.md) preserve the failed original range check and its correction. See [the replay guide](orbit/README.md). A local source archive called Study has the code and summary tables. Use the [Rates ZIP](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Rates.zip) or a complete Git checkout to include all 64 individual proofs. From the directory above orbit, run **python orbit/widen.py results.py --verify**. The abbreviated recheck.py only recalculates the test decisions from CSV files and exercises the mathematical controls. It does not perform this full proof pass.

The two synthetic controls in [contrast.py](orbit/contrast.py) use 4,309 distinct probabilities. One shared table needs at least 266 values to match the binary64 output on the original example. The number falls to 105 if the logits are strongly clustered. Run **python orbit/contrast.py** in Study or Rates to check both. A further exact comparison with the rational PGR4 output is in [table.py](orbit/table.py), outside the main test. Run **python orbit/table.py** in Rates or the full Git tree.

## Try the probability codec

Notes 05 through 08 address a second problem. Once a teacher predicts the next token, how much space does it take to keep **all** its probabilities? The record uses 16 bytes plus one byte per possible token. The grouped encoder pays for group labels, tables and padding. It competes against any single shared table with 256 values, allowing that table to be fitted separately for each prompt with free centers.

[Small Codec download](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Codec.zip) · [Commands and limitations](norm/README.md) · [Interactive comparison](https://grapheneaffiliate.github.io/precisiongpt/packed/rounding.html)

Start in the extracted folder containing norm and phase. The demo makes its own data. The default mode preserves each source probability in expectation under exact arithmetic with fair random bits. The second mode optimizes its phase on fixed geometric grids. A frozen random record has its own distribution.

~~~sh
python -m pip install numpy==2.5.5
python norm/cli.py demo --seed 17
python norm/cli.py demo --mode closest
~~~

For the full comparison on saved records, use this Study directory on x86-64 Linux with G++. Use a scratch copy to protect the archive. The first verification checks all primary deterministic certificates. The second regenerates and checks every-draw bounds from the same archived inputs. The numerical archive uses jointly permuted token positions.

~~~sh
bash norm/build.sh
python norm/audit.py --all
python phase/study.py
python phase/outcomes.py
python inverse/verify.py --all
~~~

The final command independently checks the smallest matching table sizes using integer arithmetic. These [inverse comparisons](inverse/README.md) were added after the locked tests. The ordinary recheck below recomputes aggregate tables from saved measurements without compiling C++. The commands above check the underlying per-record inequalities. A separate counterexample in [boundary.py](norm/boundary.py) shows that a shared 242-value table can beat both example encodings on a different source.

## Try the models

The [Field kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Field.zip) includes its own Linux and Windows programs for the four-basis model and one-basis control. Extract it separately. Use **python recover.py --download field** and then **python recover.py --shared field.bin walsh**. See the [guide](field/START-HERE.txt) for the local-source option and generation commands. The [desktop check](field/desktop.json) covers eight greedy tokens on one prompt. The numerical study used a separate CPU research path.

The [CPU ZIP](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-CPU-x64.zip) contains a complete compact model at 92,422,912 bytes. Extract it before opening PrecisionGPT.exe on Windows or ./PrecisionGPT-Linux on Linux. This is an unsigned research build for Haswell-compatible x86-64 CPUs. Check the [file hashes](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/downloads/SHA256SUMS.txt). Read START-HERE.txt for prerequisites and safety information.

The [model kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Models.zip) restores the larger comparison files from the pinned public GPT-2 source. Extract it separately. Only the optional --download argument requests the 548 MB source. An existing file can be passed with --source instead. The first two commands require only Python 3.11+. The third requires NumPy.

~~~sh
python recover.py --download rows
python recover.py --shared rows.bin mixed two local matrix signed
python recover.py --source model.safetensors stock teacher
~~~

Open one with the CPU program using **--model PATH/TO/rows.bin**. Each reconstructed model is verified by SHA-256. These finished binaries are ordinary study files with no patches applied at runtime. Stock and teacher can be regenerated with the compact NumPy implementation. Six fitted outputs use stored prefixes or reversible differences and the unchanged suffix. The full inference reproduction below builds the parent controls and the models from scratch.

## Check the evidence offline

The commands in this section start in the directory containing this README. Use a clean checkout of the tag or the extracted Study archive. CPython 3.12 and NumPy 2.5.5 were used. Leave Python assertions enabled. The initial SHA-256 pass checks the delivered research files. Verification of the archive itself is available from the release.

~~~sh
python recheck.py --hash-only
python -m pip install numpy==2.5.5
python recheck.py
~~~

The last command works on a temporary copy. It reruns the mathematical checks, the discrete proof verifier, the exhaustive row search and the analyses from paired observations, including unsuccessful comparisons. It performs no inference or downloads. It compares numerical summaries with tolerances for floating-point variation. The paper PDFs, prebuilt models and program ZIPs have separate release or repository hashes. Generated ZIP metadata and paths are outside the scientific comparison.

### Short independent checks

The integer proof reader uses the standard library. It checks a real 12-pair row using arbitrary-precision arithmetic, including negative objective differences. The objective is a rounded calibration loss relative to a reference, so a negative value is permitted.

~~~sh
python price/price.py check price/gpt2-row.json price/gpt2-proof.json
python price/price.py check price/example.json price/example-proof.json
python secant/policy.py
~~~

For the sharp bound, add the secant folder to the import path or change into it.

~~~python
from frontier import envelope, extreme
a, b = extreme(2.0, 0.01)       # log probabilities on three outcomes
print(float(envelope(2.0, 0.01)))
# 0.000262649856889... nats of worst additional one-sided overstatement
~~~

Here the first argument bounds the absolute log probability ratio and the second bounds Chernoff information. This result concerns a probability-space approximation. Details and the proof of sharpness are on pages 5–7 of the finite-difference paper. The mathematical arguments are open to independent review. No priority claim is intended.

## Read the evidence by question

| Question | Frozen values and source |
|---|---|
| How does the pattern byte work? | [Geometry](field/geometry.md) · [Theorem](field/theorem.md) · [Witnesses](field/cover.json) · [Results](field/data/report.json) |
| Which storage comparisons can I verify? | [Frozen inputs](norm/frozen.json) · [Results](norm/data/report.json) · [Per-input integer audit](norm/data/audit.json) |
| How does the normalization correction work? | [Mean-preserving encoder](phase/martingale.py) · [Bounds](phase/envelope.py) · [All draws](phase/data/report.json) |
| What is the connection to information theory? | [Log grids](phase/loground.py) · [Channel](phase/channel.py) · [Numerical checks](phase/verify_channel.py) |
| Does row selection survive another panel? | [Larger C4 test](confirmation/protocol.txt) · [Scores](confirmation/data/report.json) |
| When do continuous split gains diminish? | [Theorem and proof](paper/splitting.tex) · [Exact four-variable reversal](price/split_test.py) · [Different exponents](price/identity.py) |
| Which shared curves are ruled out? | [Earlier response tables and envelope checks](curve-audit/) |
| How much does the Fisher sum miss? | [Design](tangent/plan.txt) · [Forward derivatives](tangent/probe.py) · [Per-window measurements](tangent/data/results.json) |
| What does one integer proof contain? | [Problem](price/gpt2-row.json) · [Proof](price/gpt2-proof.json) · [Independent exhaustive result](price/gpt2-exhaustive.json) |
| Can a pair fit into 36 bytes? | [Encoder](equaltotal/paircodec.py) · [CPU code](fast/native/) · [Design](equaltotal/plan.txt) |
| How much came from tuning? | [Scalar, operand and coupling controls](equaltotal/data/challenge.json) · [Row decision](levels/row_plan.txt) · [Per-arm data](levels/data/) |
| Does it transfer? | [C4 documents](replication/data/) · [Qwen3 4.5 stored bits](second/data/) · [Earlier Qwen3 Q5 trial](calibrated/results/qwen/) |
| How well do signed scores predict switches? | [Protocol](secant/protocol.txt) · [Row scores](secant/data/scores.csv.gz) · [Development](secant/data/calibration_report.json) · [Separate C4 confirmation](secant/data/followup/) |
| What does the smaller download improve? | [Compact design](calibrated/eval_plan.txt) · [Paired results](calibrated/results/report.json) |
| What happened in the CPU program? | [Native last-position comparisons](fast/checks/) · [Matched request timings](fast/timings/) · [Timing protocol](fast/design.txt) |
| Are there energy measurements? | [Independent public measurements](energy/context.py) · [Optional package meter](energy/meter.py) |

For the earlier studies we have local plans, input hashes and the order of the analysis. Five later protocols have public timestamps.

- The [larger C4 comparison](https://github.com/grapheneaffiliate/precisiongpt/tree/b9d861bf15d64b405b60676b418db0e1dfb20fe6/research/v11/confirmation) locked both model panels and tested row selection against three controls each.
- The [deterministic record](https://github.com/grapheneaffiliate/precisiongpt/tree/d75e847bd411bc48a8ef3f75af4e0367aa86082e/research/v11/norm) locked its plan and analysis before test scoring.
- The [randomized record](https://github.com/grapheneaffiliate/precisiongpt/tree/711993f17bcbb69925aafdcfbb3c8d9aa42a42fc/research/v11/phase) was developed during the deterministic run and locked before inspecting its scores. It reuses the same 96 inputs.
- The [shuffled-list study](https://github.com/grapheneaffiliate/precisiongpt/tree/ce6eab29afa0a90f41bbf83472d041feab006cfe/research/v11/orbit) locked a new panel of 64 records. The [range amendment](orbit/amendment.md) records the subsequent change to integer arithmetic.
- The [rounding-pattern study](https://github.com/grapheneaffiliate/precisiongpt/tree/635fa7c817eb9d7b393272d38dde1a77e09e88da/research/v11/field) locked all six model files, analysis and 256 new C4 windows before scoring.

Repeating the analysis does not turn an earlier test into a fresh holdout. LAMBADA comparisons use last-word exact match, with the eligibility checks in code. See each study for its own window offsets and sample sizes. Intervals resample whole paired windows, documents or tasks. They condition on the fitted files.

## Repeat inference from the original inputs

A full run is much larger than the offline checks. Plan for multiple CPU hours, roughly 20 GB of working space and a 64-bit Linux x86-64 system with AVX2 or better. We used separate CPU paths for the research engine and deployed program. Compiler, GGML dispatch, PyTorch scheduling and floating-point reductions affect exact file hashes. Watch for the first differing base hash. Keep the original archive and any repeat in separate directories.

Use a new Python 3.12 environment with GCC/G++, CMake, Ninja, OpenMP and a recent GNU/Linux user space. Begin next to this README. The preparation step fetches pinned model, tokenizer, corpus and GGML sources. Check the original licenses before running. No test set text or user prompts are in the archive.

~~~sh
python -m venv ../precision-env
. ../precision-env/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r engine/requirements.txt
python new_run.py ../repeat
cd ../repeat/engine
bash ../run.sh prepare
bash ../run.sh checks
bash ../run.sh fit
bash ../run.sh evaluate
bash ../run.sh tangent
bash ../run.sh c4
bash ../run.sh finite
~~~

The name after new_run.py must be a directory that does not yet exist. The helper creates an isolated source tree with the older anchor choices and no newer scores. The engine directory is the working directory for every run.sh command. Fitting uses one thread for the native grid searches, then four for comparisons. Each stage can write large cache files. The primary, row, first C4 and signed follow-up samples have distinct manifests. After fitting, evaluate the samples in order. A new run must make its own manifests before scoring. Keep its snapshots and logs for comparison. Never put newly generated measurements into the archived tree.

Additional experiments from the same prepared engine directory follow. Run them one at a time.

~~~sh
bash ../run.sh compact
bash ../run.sh q5
bash ../run.sh q4
bash ../run.sh confirmation
bash ../run.sh cache
bash ../run.sh rounding
bash ../run.sh inverse
python -m pip install scipy==1.17.0
bash ../run.sh orbit
bash ../run.sh field
bash ../run.sh desktop
bash ../run.sh native
bash ../run.sh meter
bash ../run.sh verify-linux
bash ../run.sh timing
~~~

The field stage requires the preceding C4, confirmation and orbit manifests and the earlier calibration results. It rebuilds the two pattern models before creating a fresh lock. The desktop stage builds the separate Linux program for format 38. Use **bash ../run.sh desktop windows** with MinGW-w64 to include the Windows program.

The cache stage can run after prepare with the Qwen3 inputs downloaded. Run the rounding and inverse stages after cache. The orbit stage needs the previous C4 lists in the c4, finite and confirmation runs, and the cache manifest. Use the same pinned packages as those runs and SciPy 1.17.0 for proposing weights. The final verifier needs only NumPy. The Qwen trials use a pinned Qwen3-0.6B checkpoint and require Transformers. Each matrix has its own packed payload. The Q4 study keeps the shared FP32 section in a separate physical file and counts it in every total. The x86-64 program runs GPT-2 only. A timing run requires an otherwise idle host and a fresh timings directory. The published compact timing used the original 1.0.0 Linux program. To repeat that comparison, place the verified [1.0.0](https://github.com/grapheneaffiliate/precisiongpt/releases/tag/v1.0.0) Linux executable in engine/runtime/bin/PrecisionGPT, then run these commands from engine.

~~~sh
export PYTHONPATH="$PWD"
python ../fast/timing.py compact
python ../fast/timing_stats.py compact
~~~

For the separate balanced 48-prompt timing test use **bash ../run.sh extension** after both original timing panels, the finite-change experiment and the native build. It checks the exact multiline token sequences for all timing panels and compares the models again on the newer executable.

For the Windows comparison, install the POSIX variant of MinGW-w64 and Wine, use the native stage with a second argument of windows and set WINELOADER to the path of wine64. The verify-wine stage scores the Windows executable under Wine and summarizes both platforms. An eight-prompt cross-path check is separate. The final strict assertion in fast/native_check.py failed in the original run. The controls common to the earlier executable matched that executable exactly, but the native and PyTorch paths differed. Consequently each native comparison uses its own teacher. The native study reuses only the last positions of the 256 prompts. It does not provide 256 additional independent examples.

## What to measure on hardware

Download [Meter](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-Meter.zip) alongside the [CPU kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/downloads/PrecisionGPT-v1.1.0-CPU-x64.zip). Extract both. Put model.bin from the CPU kit beside Meter.exe or Meter-Linux. Open the program, choose **Q** and check the resulting runs.csv in the included Results.html. Choose **T** for the full timing panel. On Windows, **E** repeats each phase eight times for optional external package logging. Read [START-HERE](portable/START-HERE.txt) for Linux powercap, the separate Windows HWiNFO estimate, optional full model comparisons and boundaries. The files stay local. The default compares complete compact models in the same current runtime.

To rebuild this tool from scratch with the study, first finish the fit, evaluation, compact, finite and native stages. The meter stage regenerates the panel, a reversible compact patch, the single-file analyzer and the Linux program. Add windows after meter to cross-build that program too, after the matching native build. Run **node ../portable/test_analysis.js** for optional in-memory tests of the analyzer. These simulated inputs have no role in the results.

The cloud CPU used here exposed no energy counter. No PrecisionGPT energy number is reported. The standalone CLI measures elapsed time. The energy directory contains two separate tools.

1. Run **python energy/context.py** from the archive directory to check the energy example in paper 02. It reads two SHA-256-pinned CSVs from [Aditi Patodiya's public dataset](https://huggingface.co/datasets/aditiPatodiya/code-llm-gguf-energy-per-solve/tree/bf11619fcc8c2db57b15803579fc1fc18e8969eb) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We select the matching 3B records, sum marginal rail energy, cross-check the configuration totals and divide by generated tokens. The source [study](https://arxiv.org/abs/2611.17605) used different models and an Apple M2. Its time windows include prompt processing and generation together.
2. The optional **energy/meter.py** is a new experiment on a dedicated Linux host with a readable powercap package counter. Run it from the prepared engine directory. Pin four separate physical cores on the same package before Python starts. Inspect **python ../energy/meter.py --help** for parameters. Supply an actual conservative upper bound for package watts to validate counter wraps. Use a new output directory, then run **python ../energy/score.py DIRECTORY**. It counts gross package energy for prefill and cached decode on the packed PyTorch path. It excludes model loading and does not measure the wall socket, separate DRAM rails, or the native CLI. No sensor reading can be inferred from the token rate alone.

## Sources and terms

The program and derived models use OpenAI GPT-2 small ([checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)), with the original [modified MIT notice](licenses/gpt2-LICENSE.txt). See the [upstream notices](licenses/), [pinned downloads](engine/fetch.py), [Qwen revision](engine/qwen_fetch.py) and [C4 revision](replication/documents.py). The training texts and original model checkpoints are fetched separately under their source terms. The published summary tables include only the measurements, selection identifiers and hashes required for inspection. The archive also includes a historical upstream GPT-2 readme. No right to redistribute unrelated checkpoints or texts is implied.

To rebuild the nine PDFs, run pdflatex twice on each of splitting.tex, packed.tex, secants.tex, matrix.tex, cache.tex, phase.tex, orbit.tex, cost.tex and field.tex from paper/ with a TeX distribution that provides the packages listed in style.tex. Use a working copy so build byproducts stay separate from the archive.

