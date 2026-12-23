#!/usr/bin/env bash
# Full pipeline: build dataset -> validate -> smoke -> experiment.
#
#   ./run_all.sh                              defaults from configs/default.yaml
#   ./run_all.sh --seeds "42 43 44" --workers 8
#   ./run_all.sh --smoke-only                 stop after the wiring check
#   ./run_all.sh --skip-build                 reuse the existing dataset
#   ./run_all.sh --background                 detach and log to run.log
#
# Stage 2 is a gate: if the benchmark cannot discriminate, or a reward term has
# saturated, the pipeline stops. Results from an invalid benchmark are worse
# than no results, because they look publishable.
set -euo pipefail
cd "$(dirname "$0")"

SEEDS=""; WORKERS="1"; STEPS=""; OUT=""; DEVICE=""
SMOKE_ONLY=0; SKIP_BUILD=0; BACKGROUND=0; EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds)      SEEDS="$2"; shift 2 ;;
    --workers)    WORKERS="$2"; shift 2 ;;
    --train-steps) STEPS="$2"; shift 2 ;;
    --out-dir)    OUT="$2"; shift 2 ;;
    --device)     DEVICE="$2"; shift 2 ;;
    --smoke-only) SMOKE_ONLY=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --background) BACKGROUND=1; shift ;;
    --set)        shift; while [[ $# -gt 0 && "$1" != --* ]]; do EXTRA+=("$1"); shift; done ;;
    -h|--help)    sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

VPY=".venv/bin/python"; [[ -x "$VPY" ]] || VPY=".venv/Scripts/python.exe"
[[ -x "$VPY" ]] || { echo "no virtualenv — run ./setup.sh first" >&2; exit 1; }

if [[ $BACKGROUND -eq 1 ]]; then
  ARGS=(); [[ -n "$SEEDS" ]] && ARGS+=(--seeds "$SEEDS")
  ARGS+=(--workers "$WORKERS")
  [[ -n "$STEPS" ]] && ARGS+=(--train-steps "$STEPS")
  [[ -n "$OUT" ]] && ARGS+=(--out-dir "$OUT")
  [[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
  [[ $SKIP_BUILD -eq 1 ]] && ARGS+=(--skip-build)
  [[ $SMOKE_ONLY -eq 1 ]] && ARGS+=(--smoke-only)
  [[ ${#EXTRA[@]} -gt 0 ]] && ARGS+=(--set "${EXTRA[@]}")
  nohup "$0" "${ARGS[@]}" > run.log 2>&1 &
  echo "started in background (pid $!) -> run.log"
  echo "  tail -f run.log"
  exit 0
fi

stage() { printf '\n\033[1m%s\033[0m\n%s\n' "$*" "$(printf '=%.0s' {1..70})"; }
SETARGS=(); [[ ${#EXTRA[@]} -gt 0 ]] && SETARGS=(--set "${EXTRA[@]}")

# ---------------------------------------------------- 1. build the dataset --
if [[ $SKIP_BUILD -eq 0 ]]; then
  stage "STAGE 1/4  Build episode dataset"
  "$VPY" scripts/build_dataset.py "${SETARGS[@]+"${SETARGS[@]}"}"
else
  stage "STAGE 1/4  Build episode dataset  (skipped)"
fi

# --------------------------------------------------------- 2. validate it --
stage "STAGE 2/4  Validate the benchmark  (gate)"
if ! "$VPY" scripts/check_dataset.py "${SETARGS[@]+"${SETARGS[@]}"}"; then
  cat >&2 <<'EOF'

PIPELINE STOPPED — the benchmark did not pass validation.

A FAIL means one of:
  * too few feasible hosts per decision: every policy is forced into the same
    action, so no comparison can separate anything;
  * a rule-based allocator cannot be told apart from random: nothing learned
    can be claimed at this setting;
  * a reward term is saturated: it carries no gradient and cannot rank hosts.

Adjust configs/default.yaml (or pass --set k=v) and re-run. Tune against this
gate, never against model results.
EOF
  exit 1
fi

# ------------------------------------------------------------- 3. smoke ----
stage "STAGE 3/4  Smoke test  (wiring only, ~1 min)"
"$VPY" scripts/run_experiment.py --smoke --out-dir results_smoke "${SETARGS[@]+"${SETARGS[@]}"}"
echo
echo "Smoke is a wiring check: 400 steps, 1 seed. Do not read the ordering."

if [[ $SMOKE_ONLY -eq 1 ]]; then
  printf '\n\033[1mStopped after smoke (--smoke-only).\033[0m\n'
  exit 0
fi

# -------------------------------------------------------- 4. experiment ----
stage "STAGE 4/4  Full experiment"
ARGS=(--workers "$WORKERS")
[[ -n "$SEEDS" ]] && ARGS+=(--seeds $SEEDS)
[[ -n "$STEPS" ]] && ARGS+=(--train-steps "$STEPS")
[[ -n "$OUT" ]]   && ARGS+=(--out-dir "$OUT")
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
"$VPY" scripts/run_experiment.py "${ARGS[@]}" "${SETARGS[@]+"${SETARGS[@]}"}"

RESULTS="${OUT:-results}"
cat <<EOF

$(printf '=%.0s' {1..70})
Done. Results in $RESULTS/

  per_seed_results.csv          one row per (model, seed) — raw data
  summary.csv                   mean and sd per model per metric
  significance_vs_proposed.csv  paired t-tests, Holm-corrected

Read significance_vs_proposed.csv before quoting any ranking: a difference that
does not survive correction is not a result.
EOF
