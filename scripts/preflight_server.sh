#!/usr/bin/env bash
# Preflight check for Lyapunov-PAREX server execution (Phase 0 CPU + Phase 1 GPU).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CELLS_ROOT="${CELLS_ROOT:-/mnt/primary/early-exit/main-experiments/cells}"
CONDA_ENV="${CONDA_ENV:-edge-early-exit-v2}"

activate_conda() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$1" && -n "${CONDA_PREFIX:-}" ]]; then
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    set +u
    local base
    base="$(conda info --base)"
    # shellcheck disable=SC1090
    source "$base/etc/profile.d/conda.sh"
    conda activate "$1"
    set -u
  fi
}

echo "=== Lyapunov-PAREX Preflight ==="
echo "Repo:       $REPO_ROOT"
echo "Cells root: $CELLS_ROOT"
echo "Conda env:  $CONDA_ENV"

activate_conda "$CONDA_ENV" || echo "WARN: conda env '$CONDA_ENV' not activated; using $(which python)"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import sys, platform, importlib
print("Python:", sys.version.split()[0], "| Platform:", platform.platform())
missing = []
for pkg in ("numpy", "scipy", "pandas", "matplotlib"):
    try:
        m = importlib.import_module(pkg)
        print(f"  [OK] {pkg}: {getattr(m, '__version__', 'installed')}")
    except Exception as e:
        print(f"  [MISSING] {pkg}: {e}")
        missing.append(pkg)
if missing:
    raise SystemExit("Install dependencies first: python -m pip install -e '.[dev]'")
for opt in ("torch", "vllm", "edgeexit"):
    try:
        m = importlib.import_module(opt)
        print(f"  [OPT-OK] {opt}: {getattr(m, '__version__', 'installed')}")
    except Exception:
        print(f"  [OPT-ABSENT] {opt} (only required for Phase 1 live GPU serving)")
PY

echo "--- Checking server cell stores ---"
if [[ -d "$CELLS_ROOT" ]]; then
  python - "$CELLS_ROOT" <<'PY'
import sys
from dynamic_parex.store_adapter import discover_server_cells
found = discover_server_cells(sys.argv[1])
print(f"Found {len(found)} completed cell store(s):")
for run, plan in found:
    c = plan.get("cell", {})
    print(f"  - {run.name} (model={c.get('model')}, dataset={c.get('dataset')}, budgets={c.get('budgets')})")
PY
else
  echo "WARN: CELLS_ROOT does not exist on this host: $CELLS_ROOT"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- GPU ---"
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
fi
echo "=== Preflight Done ==="
