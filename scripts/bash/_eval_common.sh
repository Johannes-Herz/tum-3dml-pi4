# Shared helpers for the eval_*.sh scripts. Sourced, not run directly.
#   MODELS="pi4" bash scripts/bash/eval_sintel.sh     # only pi4 (default: "pi3 pi4"; pi3 = harness check)
#   MODELS="pi4 pi4x-ba" bash ...                       # pi4 with and without bundle adjustment
#   (all variants: BA_VARIANTS in src/pi4x/models.py; they share pi4's output through outputs/cache/)
#   DRY_RUN=1 bash scripts/bash/eval_sintel.sh        # print the commands without running them
set -euo pipefail

MODELS="${MODELS:-pi3 pi4}"
cd "$ROOT"
mkdir -p logs

# everything runs through uv in the project env; the harness must run from its own folder
py() {
  echo "+ python $*"
  [ -n "${DRY_RUN:-}" ] && return 0
  (cd "$ROOT/third_party/Pi3" && uv run --project "$ROOT" python "$@")
}

check_data() {
  local checker; checker="$(find "$ROOT/scripts" -name check_datasets.py | head -1)"
  [ -n "${DRY_RUN:-}" ] && { echo "+ check_datasets.py $1"; return 0; }
  uv run --project "$ROOT" python "$checker" "$1"
}

show() {  # show <title> <csv path relative to outputs/>
  local f="$ROOT/outputs/$2"
  echo "--- $1"
  if [ -f "$f" ]; then column -s, -t < "$f" 2>/dev/null || cat "$f"; else echo "(missing: outputs/$2)"; fi
}

if [ -z "${DRY_RUN:-}" ]; then
  uv run --project "$ROOT" python -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__, '| models:', '$MODELS')"
fi
