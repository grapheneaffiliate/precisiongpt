# PrecisionGPT reproducibility guide

This is a research implementation for GPT-2 small. It includes a standalone discrete allocator, an inference-time change to the treatment of activation rounding in an existing low-rank correction, and an independently checkable scheduling example. The shipped model uses the all-before policy. The 24-switch experiment uses a separate Q8_0 table and a fixed logit panel. It is intentionally excluded from model selection.

Use a working copy, run commands in this directory and keep Python assertions enabled. The archived results preserve exact CSV bytes, including their line endings. Check the original archive with **sha256sum -c SHA256SUMS.txt** before running programs that regenerate outputs.

## 1. Reproduce the released allocation with only Python 3.10+

    python optimizer.py results/ledger.csv --bytes 92426112 --fixed 3640640 --tail wte.weight --risk 0.5 --out allocation.json
    python test_solver.py
    python check_certificate.py

Expect 92,422,912 bytes for the allocation, 1,260 exhaustive small cap checks and certificate winner 459204. The fast certificate check trusts the enclosed interval matrices. For a full arithmetic audit, extract the separate schedule proof ZIP, change into its folder and follow its README, or see [PROOF.md](PROOF.md). The 100 MB input is only in that archive.

To use your own cost table, make a CSV with **unit,format,bytes,loss**. Rows with the same unit are mutually exclusive. The last field can instead be several numeric per-observation columns. Use measured positive file sizes and the same calibration examples for each option. Choose a total cap including fixed payload. Scores are mean loss plus an optional penalty times standard error, rounded once per row to the nearest 10⁻¹² with ties to even. A nonzero penalty requires repeated observations. Smaller scores are better. The returned price test also identifies when no nonnegative scalar price can select every chosen format. The optimizer is exact on this additive table. Validate the assembled map on data independent of selection. Large frontiers can exhaust memory.

## 2. Check the reported results without downloading a model

With Python 3.12 and NumPy 2.5.5, recompute the full comparative report from the numeric data.

    python report.py --out rechecked.json
    python test_mask.py

The stored report is results/report.json. The first command reads the CSVs and recorded checks, validates matched rows and hashes, resamples the paired data and verifies the integer certificate. It does not execute inference or reconstruct the enclosure from scratch. The second independently checks small masks against exhaustive search and writes results/mask_check.json. See experiment.md, extension.md, mask_test.md and timing_protocol.md for the scope and timing of each decision. The score ledger, frozen model maps, per-window losses, task hits and request timings contain numeric measurements and IDs. The model builder downloads the original public data separately.

## 3. Build one runnable model from the allocation

Use Linux x86-64, Python 3.12 in a virtual environment, recent GCC and G++, CMake, Ninja, bash and GNU binutils. Allow several GB of storage. This path needs network access for pinned inputs and the GGML source. It does not require an API token or GPU. Use an AVX2 and FMA capable processor for the Haswell native target. Keep untrusted weight files out of the runtime.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
    python -m pip install -r requirements.txt
    export PILOT_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
    bash build.sh
    python build_model.py --map allocation.json --out demo
    bash native/build.sh linux
    strip -o demo/PrecisionGPT build-linux/PrecisionGPT
    demo/PrecisionGPT --prompt "The first time I saw the ocean" --count 32 --threads 4

The same builder accepts a browser-exported allocation JSON. It validates all choices, byte accounting and a file round trip. It does not remeasure quality. To cross-compile with the POSIX-threaded MinGW-w64 x64 compiler and binutils, use **bash native/build.sh windows**, then copy build-windows/PrecisionGPT.exe beside demo/model.bin and demo/tokens.bin. Run a trusted build with the binaries together. A prompt is handled locally. The runtime is a small, unaligned GPT-2 continuation demo. It may repeat itself and produce inaccurate or offensive text. No user prompts are transmitted.

For the released build, model.bin SHA-256 is ed92fd72b9d101df91667bd22bbdbec4c752528b7d349346b24f851e2f120d98 and tokens.bin is 26d5410b9b4220bee935a1264c7d92228cf852e79bb88a37a27e3721c01dd785. An independent clean build on the same machine reproduced both hashes. Different CPUs, BLAS libraries, eigenvector signs, compiler flags and floating-point reductions can change files or predictions. Check an exact source copy against its own frozen manifest.

## 4. Repeat the expensive experiments

Use a fresh source copy with the environment and build from section 3. Keep the packaged results elsewhere. Start with no cached runtime folder. Only use the following rename on this new working copy with no existing recorded-results folder. Python scripts deliberately refuse to overwrite some results. Allow time for each stage, substantial memory, and at least 10 GB free for data, alternative models, optional Qwen and scratch files.

    mv results recorded-results
    mkdir results
    python calibrate.py
    python tables.py
    python choose.py
    python evaluate.py
    python mechanism.py
    python test_solver.py > results/solver_checks.json
    python test_reorder.py
    python test_mask.py
    PILOT_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python transfer.py

The first three steps use validation data. The manifest is fixed before testing. The model intervention scores, frozen control, original Q4_0 comparison and compact target are all retained. Reproduction of a different tuning outcome may require extending the fixed lists of control names in the analysis scripts. The Qwen evaluation downloads the separate model. It changes only its shared vocabulary table and uses a full precision body. No Qwen weights are redistributed here.

To repeat the exploratory mask study in the same working copy, preserve the calibration cache. The verifier requires the exact release input digest. A different machine can produce a numerically distinct table. Use the independently supplied panel for a portable audit of this instance.

    export PILOT_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python mask_experiment.py
    python mask_experiment.py --refine
    python proof_input.py --scratch
    bash certify.sh runtime/proof/panel.bin runtime/proof/observed.bin
    python check_certificate.py
    export PILOT_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

To reproduce the native tests, first build Linux and Windows from section 3. The Wine stage requires a working x64 Wine installation with WINELOADER set to the executable path. Run each test in the relevant host environment. Windows results in the archive were obtained under Wine, with no physical Windows power or speed measurement.

    mkdir -p runtime/bin
    strip -o runtime/bin/PrecisionGPT build-linux/PrecisionGPT
    x86_64-w64-mingw32-strip -o runtime/bin/PrecisionGPT.exe build-windows/PrecisionGPT.exe
    python export_tokenizer.py
    python check_native.py runtime/bin/PrecisionGPT
    python check_native.py runtime/bin/PrecisionGPT.exe --wine
    python native_panel.py

Run timing only with no other heavy work. These commands require the frozen model files from choose.py. The first uses the PyTorch/GGML model in a common process. The second uses the packaged Linux executable with a fresh process per request. Timed regions exclude model loading and tokenization.

    python measure.py
    python measure_native.py
    python report.py

The full report requires all stages including native results, transfer and certificate. For a partial audit use **python report.py --partial** or **python report.py --timing-only --timing results/timing**. In a new run the exact executable hash, numeric files, calibration scores and timings are expected to depend on the system.

## Energy measurement

The archive has no measured joules. On a dedicated Linux machine with authorized readable powercap counters, supply the package's energy_uj file to measure.py. Bind all threads to that same package, check the counter name and range, and ensure a phase is much shorter than the wrap time. Record CPU configuration, temperatures, competing activity, clocks and system power policy independently. Use a new output path. For example, after setting PACKAGE_COUNTER to the actual path and selecting the correct package with CPU affinity, run

    python measure.py --counter "$PACKAGE_COUNTER" --out energy-run
    python report.py --timing-only --timing energy-run --out energy-report.json

The boundary is gross package energy and includes system activity on that package. External DRAM and wall power require other instrumentation. Each prefill selects the first token. Decode adds 31 cached tokens. Divide total prefill and decode joules by 32 generated tokens per request. This meter covers only the research runtime. The shipped CLI requires its own measurement. See timing_protocol.md for the acceptance criteria.

## Attribution

The GPT-2 model is derived from OpenAI GPT-2 small and uses GGML CPU kernels. Upstream licenses are in licenses/. See fetch.py and qwen_fetch.py for immutable public input versions and checksums. Dataset text is not bundled. Dataset and model terms continue to apply. No affiliation with the upstream projects is implied. The accompanying article compares the method with low-rank correction, output centering, hardware-aware allocation and softmax verification research. The work is a research prototype and has not received external peer review.
