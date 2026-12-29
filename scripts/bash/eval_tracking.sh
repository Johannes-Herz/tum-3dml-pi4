#!/bin/bash
# Panoptic Studio: 2D and 3D point tracking, APD / AJ (paper Table 4a). pi4 only: pi3 has no tracker.
#   CLIPS=mini bash scripts/bash/eval_tracking.sh    (in a GPU session: 6 clips, tests the pipeline)
#   bash scripts/bash/eval_tracking.sh               (all 50 clips, comparable with the paper)
#   sbatch scripts/bash/eval_tracking.sh             (from the login node; log in logs/)
#SBATCH --job-name=eval-tracking
#SBATCH --gpus=1
#SBATCH --exclude=TUINI15-VC51
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null \
     || git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
MODELS=pi4
source "$ROOT/scripts/bash/_eval_common.sh"

CLIPS="${CLIPS:-all}"
check_data tracking
py "$ROOT/scripts/python/tracking_infer.py" --dataset pstudio --clips "$CLIPS"

echo; echo "=================== Results ==================="
py "$ROOT/scripts/python/tracking_eval.py" --dataset pstudio --clips "$CLIPS"
