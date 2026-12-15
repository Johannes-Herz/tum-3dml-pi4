#!/bin/bash
# NRGBD (dense keyframes): multiview reconstruction Acc / Comp / NC (paper Table 2d).
#   bash scripts/bash/eval_nrgbd.sh                  (in a GPU session)
#   sbatch scripts/bash/eval_nrgbd.sh                (from the login node; log in logs/)
#   MODELS=pi4 bash scripts/bash/eval_nrgbd.sh       (skip the pi3 check)
# The first run builds a dataset cache in data/dataset_cache/ (takes a while once).
#SBATCH --job-name=eval-nrgbd
#SBATCH --gpus=1
#SBATCH --exclude=TUINI15-VC51
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null \
     || git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/scripts/bash/_eval_common.sh"

DS='eval_datasets=[NRGBD-dense]'
check_data nrgbd

for m in $MODELS; do
  echo; echo "=== $m: multiview reconstruction"
  py mv_recon/eval.py model=$m "$DS"
done

echo; echo "=================== Results ==================="
echo "Paper (mean): pi4 Acc 0.0149, Comp 0.0172, NC 0.894 | pi3 Acc 0.0128, Comp 0.0136, NC 0.874"
for m in $MODELS; do
  show "$m NRGBD-dense" "$m/mv_recon/NRGBD-dense-metric.csv"
done
