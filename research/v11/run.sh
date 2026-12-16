#!/usr/bin/env bash
# Always start in the engine subdirectory of a new_run.py working copy.
set -euo pipefail
test -f base_models.py
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
workers() { export PILOT_THREADS="$1" OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1"; }
workers 4
case "$1" in
  prepare)
    bash build.sh
    bash ../compile.sh
    python base_models.py
    ;;
  checks)
    python ../equaltotal/paircodec.py
    python ../equaltotal/test_rays.py
    python ../equaltotal/test_pairs.py
    python ../equaltotal/audit_solver.py --check
    python ../levels/check_modes.py
    python ../levels/test_search.py
    python ../calibrated/test_grid.py
    ;;
  fit)
    workers 1
    python -u ../equaltotal/train.py
    ALLOC_CACHE=../equaltotal/cache python -u ../equaltotal/allocate.py
    python -u ../equaltotal/audit_solver.py --real
    python -u ../price/export_row.py
    python ../price/enumerate_row.py
    python -u ../levels/optimize.py
    python -u ../levels/affine.py
    workers 4
    python -u ../levels/choose_rows.py
    python -u ../equaltotal/challenge.py --dev --freeze
    python -u ../levels/evaluate_levels.py --dev --freeze
    python ../equaltotal/artifact_check.py
    ;;
  evaluate)
    python -u ../equaltotal/challenge.py --wiki
    python ../equaltotal/primary_check.py
    python -u ../levels/evaluate_levels.py --wiki
    python -u ../equaltotal/challenge.py --tasks
    python ../equaltotal/statistics_paired.py
    python -u ../levels/evaluate_levels.py --tasks
    python ../levels/stats.py
    ;;
  c4)
    python -u ../replication/documents.py --freeze --score
    python ../replication/analyze.py
    ;;
  compact)
    python base_models.py --compact
    python -u ../calibrated/phase1.py
    python -u ../calibrated/tune.py
    python -u ../calibrated/joint.py
    python -u ../calibrated/tune.py head1.0_side head1.0_codes head1.0_joint
    python -u ../calibrated/combine.py
    python -u ../calibrated/shift.py
    python -u ../calibrated/sweep.py
    python -u ../calibrated/blind.py --freeze --wiki --tasks
    python ../calibrated/summarize.py
    ;;
  tangent)
    python -u ../tangent/probe.py
    python ../tangent/analyze.py
    ;;
  finite)
    python -u ../secant/calibration.py train
    python -u ../secant/calibration.py swaps
    python -u ../secant/selection.py
    python ../secant/analyze.py --dev-only
    python -u ../secant/confirm.py --lock --run
    python ../secant/analyze.py
    python ../secant/headcheck.py
    python ../secant/spanstudy.py
    ;;
  cache)
    bash ../norm/build.sh
    python ../norm/validation.py
    python ../norm/check_rank.py
    python ../norm/boundary.py
    python -u ../norm/registry.py
    python -u ../norm/run.py gpt2
    python -u ../norm/run.py qwen3
    python ../norm/stats.py
    python -u ../norm/audit.py --all --output ../norm/data/audit.json
    ;;
  inverse)
    bash ../inverse/build.sh
    python ../inverse/exhaust.py
    python -u ../inverse/solve.py gpt2
    python -u ../inverse/solve.py qwen3
    python ../inverse/summary.py
    ;;
  rounding)
    python ../phase/checks.py
    python ../phase/verify_channel.py
    python ../phase/check_packet.py
    (cd ../phase && sha256sum -c lock.sha256)
    python -u ../phase/study.py
    python ../phase/outcomes.py
    ;;
  orbit)
    python ../orbit/widen.py check
    python ../orbit/selfcheck.py
    python ../orbit/amplify.py
    python ../cost/check.py
    python ../orbit/manifest.py
    python -u ../orbit/widen.py experiment.py gpt2
    python -u ../orbit/widen.py experiment.py qwen3
    python ../orbit/widen.py results.py
    python -u ../orbit/widen.py results.py --verify
    bash ../inverse/build.sh
    python ../orbit/contrast.py --build
    python -u ../orbit/enclosures.py --build
    python -u ../orbit/table.py --build
    ;;
  field)
    workers 1
    bash ../field/build.sh
    python ../field/geometry.py
    python ../field/cover.py
    python ../field/upper.py
    python ../field/checks.py
    python -u ../field/fit_model.py
    python -u ../field/registry.py
    workers 4
    python -u ../field/run.py
    python ../field/analyze.py
    ;;
  desktop)
    python ../field/standalone.py
    if [ ! -e ../field/offline/vendor ];then ln -s ../../engine/vendor ../field/offline/vendor;fi
    bash ../field/offline/native/build.sh linux
    if [ "$#" -gt 1 ] && [ "$2" = windows ];then bash ../field/offline/native/build.sh windows;fi
    ;;
  confirmation)
    python -u ../confirmation/registry.py
    python -u ../confirmation/run.py gpt2
    python -u ../confirmation/run.py qwen3
    python ../confirmation/analyze.py
    ;;
  q5)
    python -u ../calibrated/qwen_transfer.py
    python ../calibrated/qwen_summary.py
    ;;
  q4)
    workers 1
    python -u ../second/transfer.py train
    workers 4
    python -u ../second/transfer.py evaluate
    python ../second/analyze.py
    ;;
  native)
    if [ ! -e ../fast/vendor ]; then ln -s ../engine/vendor ../fast/vendor; fi
    bash ../fast/native/build.sh linux
    if [ "$#" -gt 1 ] && [ "$2" = windows ];then bash ../fast/native/build.sh windows;fi
    ;;
  meter)
    python ../portable/panel.py
    python ../portable/assemble.py runtime/models/projected.bin ../calibrated/runtime_codes.bin
    bash ../portable/build.sh linux
    if [ "$#" -gt 1 ] && [ "$2" = windows ];then bash ../portable/build.sh windows;fi
    ;;
  verify-linux)
    python -u ../fast/native_score.py linux
    ;;
  verify-wine)
    python -u ../fast/native_score.py wine
    python ../fast/native_stats.py
    ;;
  extension)
    python -u ../fast/runtime_extension.py
    python ../fast/extension_stats.py
    ;;
  timing)
    python -u ../fast/timing.py full
    python ../fast/timing_stats.py full
    ;;
  *) echo "Use prepare, checks, fit, evaluate, c4, compact, tangent, finite, cache, rounding, inverse, orbit, field, desktop, confirmation, q4, q5, native, meter, verify-linux, verify-wine, timing or extension" >&2; exit 2;;
esac
