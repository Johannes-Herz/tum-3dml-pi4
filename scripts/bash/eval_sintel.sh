#!/bin/bash
# Reproduce the Sintel numbers of pi3 (harness check) and pi4 (paper check).
#
# Run from the repo root on the cluster, either
#   interactively on a GPU node:   bash scripts/eval_sintel.sh
#   or as a Slurm job:             sbatch scripts/eval_sintel.sh
#
# Needs: `uv sync` done, data/sintel/training present, third_party/Pi3/data -> ../../data.
#SBATCH --job-name=sintel-eval
#SBATCH --gpus=1
#SBATCH --exclude=TUINI15-VC51
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Repo root: from the script's own location; under sbatch the script runs from a spool copy,
# so fall back to the folder sbatch was called from.
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null \
     || git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
cd "$ROOT"
mkdir -p logs

# Weights cache outside the home quota (change if your cluster has a scratch/work dir)
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"

# Python env: the uv project env by default; on the ML3D cluster (driver 525) use the cu118 env:
#   VENV=/cluster/52/<user>/venvs/pi4-cu118 bash scripts/.../eval_sintel.sh
source "${VENV:-$ROOT/.venv}/bin/activate"
python -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__)"
python "$(find scripts -name check_sintel.py | head -1)" data/sintel/training

cd third_party/Pi3   # the harness must run from its own root
# Quote the list arguments, otherwise bash tries to expand the [ ] brackets
DS='eval_datasets=[sintel]'

echo "=== pi3: video depth (harness check)"
python videodepth/infer.py model=pi3 "$DS"
python videodepth/eval.py  model=pi3 "$DS"

echo "=== pi4: video depth"
python videodepth/infer.py model=pi4 "$DS"
python videodepth/eval.py  model=pi4 "$DS"

echo "=== pi3 + pi4: camera pose"
python relpose/eval_dist.py model=pi3 "$DS"
python relpose/eval_dist.py model=pi4 "$DS"

echo
echo "=== Results (paper: pi4 AbsRel 0.160 / delta1 77.0 | ATE 0.0318, RPE-t 0.0166, RPE-r 0.2527)"
echo "===          (paper: pi3 AbsRel 0.211 / delta1 72.7 | ATE 0.0733, RPE-t 0.0390, RPE-r 0.2773)"
for m in pi3 pi4; do
  echo "--- $m video depth:"; cat "outputs/$m/videodepth/sintel-metric-scale&shift.csv"
  echo "--- $m pose:";        cat "outputs/$m/relpose-distance/sintel-metric.csv"
done