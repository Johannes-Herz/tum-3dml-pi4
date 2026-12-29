#!/bin/bash
# Sintel: monocular depth (paper Table 2a), video depth (2b), camera trajectory (2c).
#   bash scripts/bash/eval_sintel.sh                 (in a GPU session)
#   sbatch scripts/bash/eval_sintel.sh               (from the login node; log in logs/)
#   MODELS=pi4 bash scripts/bash/eval_sintel.sh      (skip the pi3 check)
#SBATCH --job-name=eval-sintel
#SBATCH --gpus=1
#SBATCH --exclude=TUINI15-VC51
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null \
     || git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/scripts/bash/_eval_common.sh"

DS='eval_datasets=[sintel]'
check_data sintel

for m in $MODELS; do
  if [[ $m != pi4x-ba* ]]; then  # single images: bundle adjustment does nothing, same as pi4
    echo; echo "=== $m: monocular depth"
    py monodepth/infer.py  model=$m "$DS"
    py monodepth/eval.py   model=$m "$DS"
  fi
  echo; echo "=== $m: video depth"
  py videodepth/infer.py model=$m "$DS"
  py videodepth/eval.py  model=$m "$DS"
  echo; echo "=== $m: camera trajectory"
  py relpose/eval_dist.py model=$m "$DS"
done

echo; echo "=================== Results ==================="
echo "Paper pi4: mono AbsRel 0.256 / d1 68.0 | video AbsRel 0.160 / d1 77.0 | ATE 0.0318, RPE-t 0.0166, RPE-r 0.2527"
echo "Paper pi3: video AbsRel 0.211 / d1 72.7 | ATE 0.0733, RPE-t 0.0390, RPE-r 0.2773"
for m in $MODELS; do
  [[ $m == pi4x-ba* ]] || show "$m mono depth"        "$m/monodepth/sintel-metric.csv"
  show "$m video depth"       "$m/videodepth/sintel-metric-scale&shift.csv"
  show "$m camera trajectory" "$m/relpose-distance/sintel-metric.csv"
done
