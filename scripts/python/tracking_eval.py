"""Score tracking predictions: 2D/3D APD and AJ (paper Table 4a). CPU only, also runs on Windows.

    uv run python scripts/python/tracking_eval.py --clips mini
    uv run --no-project --with numpy --with pillow python scripts/python/tracking_eval.py --clips mini --oracle

--oracle scores the ground truth against itself (must give 100 everywhere) and needs no predictions.
Writes <dataset>[-mini]-clips.csv and -metric.csv to outputs/pi4/tracking/ (outputs/oracle/... for --oracle).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi4x.tracking.data import CLIPS_PER_DATASET, FOLDERS, list_clips, load_clip
from pi4x.tracking.metrics import score_clip

# pi4 in Table 4a: mean of the 16- and 50-frame settings over all clips
PAPER = {
    "pstudio": {"2D_APD": 83.27, "2D_AJ": 72.27, "3D_APD": 64.39, "3D_AJ": 55.30},
    "adt": {"2D_APD": 93.68, "2D_AJ": 88.92, "3D_APD": 72.90, "3D_AJ": 66.30},
    "po": {"2D_APD": 91.28, "2D_AJ": 68.80, "3D_APD": 52.65, "3D_AJ": 37.62},
}
METRICS = ["2D_APD", "2D_AJ", "3D_APD", "3D_AJ", "2D_APD_native", "2D_AJ_native"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", choices=list(FOLDERS), default="pstudio")
parser.add_argument("--clips", choices=["mini", "all"], default="all")
parser.add_argument("--frames", nargs="+", type=int, default=[16, 50])
parser.add_argument("--oracle", action="store_true", help="score the ground truth itself")
parser.add_argument("--align", choices=["visible", "occluded"], default="visible",
                    help="points for the 3D fit: visible (paper) or occluded (Track4World's code)")
parser.add_argument("--visibility", choices=["visibility", "product"], default="visibility",
                    help="predicted visible if visibility >= 0.5, or visibility * confidence >= 0.5")
args = parser.parse_args()

paths = list_clips(ROOT / "data", args.dataset, args.clips)
base = ROOT / "outputs" / ("oracle" if args.oracle else "pi4") / "tracking"
rows, missing, no_points = [], [], []
for num_frames in args.frames:
    for path in paths:
        clip = load_clip(path, num_frames, with_images=False)
        if len(clip.point_ids) == 0:
            no_points.append(f"{path.stem} ({num_frames}f)")
            continue
        if args.oracle:
            pred_2d, pred_3d, pred_visible = clip.tracks_2d, clip.tracks_3d, clip.visible
        else:
            file = base / args.dataset / str(num_frames) / f"{path.stem}.npz"
            if not file.is_file():
                missing.append(f"{path.stem} ({num_frames}f)")
                continue
            with np.load(file) as pred:
                if not np.array_equal(pred["point_ids"], clip.point_ids):
                    raise SystemExit(f"{file} was made with other query points: rerun tracking_infer.py")
                pred_2d, pred_3d = pred["tracks_2d"], pred["tracks_3d"]
                score = pred["visibility"]
                if args.visibility == "product":
                    score = score * pred["confidence"]
                pred_visible = score >= 0.5
        scores = score_clip(pred_2d, pred_3d, pred_visible, clip, clip.images.shape[1:3], args.align)
        rows.append({"frames": num_frames, "clip": path.stem, "points": len(clip.point_ids), **scores})

if missing:  # averaging over whatever exists would silently give a wrong score
    raise SystemExit(f"{len(missing)} predictions missing, run tracking_infer.py first: {missing[:5]}")
if not rows:
    raise SystemExit("nothing to score")

summary = []
for num_frames in args.frames:
    part = [r for r in rows if r["frames"] == num_frames]
    if part:
        summary.append({"setting": f"{num_frames} frames", "clips": len(part),
                        **{m: np.mean([r[m] for r in part]) for m in METRICS}})
summary.append({"setting": "mean", "clips": "", **{m: np.mean([s[m] for s in summary]) for m in METRICS}})
summary.append({"setting": "paper", "clips": "", **{m: PAPER[args.dataset].get(m, "") for m in METRICS}})


def fmt(value):
    return f"{value:.2f}" if isinstance(value, float) else str(value)


base.mkdir(parents=True, exist_ok=True)
name = args.dataset + ("-mini" if args.clips == "mini" else "")
for suffix, table in (("clips", rows), ("metric", summary)):
    with open(base / f"{name}-{suffix}.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(table[0])
        writer.writerows([fmt(v) for v in row.values()] for row in table)

print(f"{args.dataset}, clips={args.clips}, 3D fit on {args.align} points, visible by {args.visibility}")
print("2D thresholds in pixels at 256x256; *_native: pixels of the dataset's images")
print("".join(f"{k:>15}" for k in summary[0]))
for row in summary:
    print("".join(f"{fmt(v):>15}" for v in row.values()))
if no_points:
    print(f"skipped, no usable points: {no_points}")
if len(paths) < CLIPS_PER_DATASET or sorted(args.frames) != [16, 50]:
    print(f"NOT comparable with the paper: {len(paths)}/{CLIPS_PER_DATASET} clips, frames {args.frames} (paper: 16 and 50)")
