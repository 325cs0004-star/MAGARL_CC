#!/usr/bin/env bash
# One-command install. Idempotent: safe to re-run.
#
#   ./setup.sh              auto-detect CPU vs CUDA
#   ./setup.sh --cpu        force the CPU build
#   ./setup.sh --cuda cu128 force a specific CUDA wheel
set -euo pipefail
cd "$(dirname "$0")"

VENV=".venv"
FORCE=""
CUDA_TAG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)  FORCE="cpu"; shift ;;
    --cuda) FORCE="cuda"; CUDA_TAG="${2:-}"; shift 2 ;;
    --venv) VENV="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- python ----
say "Python"
PY_BIN="${PYTHON:-python3}"
command -v "$PY_BIN" >/dev/null || die "$PY_BIN not found. Install Python 3.9+ first."
PY_VER=$("$PY_BIN" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
"$PY_BIN" -c 'import sys;sys.exit(0 if sys.version_info>=(3,9) else 1)' \
  || die "Python $PY_VER found, 3.9+ required."
echo "  $PY_BIN -> $PY_VER  OK"

# ------------------------------------------------------------------ gpu -----
say "Accelerator"
TORCH_INDEX=""
if [[ "$FORCE" == "cpu" ]]; then
  echo "  forced CPU build"
elif [[ "$FORCE" == "cuda" || -n "$(command -v nvidia-smi || true)" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo "unknown")
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo "?")
    echo "  detected: $GPU (driver $DRV)"
  fi
  TAG="${CUDA_TAG:-cu126}"
  TORCH_INDEX="https://download.pytorch.org/whl/${TAG}"
  echo "  installing CUDA build from ${TAG}"
else
  echo "  no NVIDIA GPU detected -> CPU build (everything still runs)"
fi

# ----------------------------------------------------------------- venv -----
say "Virtualenv: $VENV"
[[ -d "$VENV" ]] || "$PY_BIN" -m venv "$VENV"
VPY="$VENV/bin/python"; [[ -x "$VPY" ]] || VPY="$VENV/Scripts/python.exe"
[[ -x "$VPY" ]] || die "virtualenv creation failed"
"$VPY" -m pip install --quiet --upgrade pip
echo "  ready"

say "Dependencies"
if [[ -n "$TORCH_INDEX" ]]; then
  # torch first from the CUDA index, or pip may resolve a CPU-only wheel
  "$VPY" -m pip install --quiet torch --index-url "$TORCH_INDEX" \
    || die "CUDA torch install failed. Retry with: ./setup.sh --cpu"
fi
"$VPY" -m pip install --quiet -r requirements.txt
echo "  numpy, torch, PyYAML, matplotlib (map plots and result figures) installed"

# ---------------------------------------------------------------- verify ----
say "Verify"
"$VPY" - <<'PY'
import sys
import numpy, yaml, torch
dev = "cpu"
if torch.cuda.is_available():
    dev = f"cuda ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)"
print(f"  torch {torch.__version__} | cuda build {torch.version.cuda} | device: {dev}")
print(f"  numpy {numpy.__version__}")
if torch.version.cuda and not torch.cuda.is_available():
    print("  WARNING: CUDA build installed but no GPU visible — will run on CPU")
PY

cat <<EOF

Setup complete. Next:

  ./run_all.sh                 full pipeline (build -> check -> smoke -> experiment)
  ./run_all.sh --smoke-only    stop after the wiring check

EOF
