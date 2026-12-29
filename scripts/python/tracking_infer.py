"""Run pi4 on the tracking clips and save its predictions at the ground-truth query points (needs a GPU).

    uv run python scripts/python/tracking_infer.py --clips mini

Writes outputs/pi4/tracking/<dataset>/<frames>/<clip>.npz (small). Score them with tracking_eval.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi4 import Pi4

from pi4x.tracking.data import FOLDERS, list_clips, load_clip, rescale_pixels, resize_for_model

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", choices=list(FOLDERS), default="pstudio")
parser.add_argument("--clips", choices=["mini", "all"], default="all")
parser.add_argument("--frames", nargs="+", type=int, default=[16, 50])
parser.add_argument("--weights", default="yyfz233/Pi4", help="Hugging Face id or local path")
args = parser.parse_args()

paths = list_clips(ROOT / "data", args.dataset, args.clips)
model = Pi4.from_pretrained(args.weights).cuda().eval()

for num_frames in args.frames:
    out_dir = ROOT / "outputs" / "pi4" / "tracking" / args.dataset / str(num_frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths, 1):
        clip = load_clip(path, num_frames)
        if len(clip.point_ids) == 0:
            print(f"[{num_frames}f {i}/{len(paths)}] {path.stem}: no usable points, skipped")
            continue
        image_hw = clip.images.shape[1:3]
        frames = resize_for_model(clip.images)
        model_hw = frames.shape[1:3]
        batch = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div(255)[None].cuda()
        out = model(batch, query_frame=0)

        # the output is dense over the pixels of frame 0: read it at the query points
        query = rescale_pixels(clip.tracks_2d[0], image_hw, model_hw).round().astype(int)
        x = torch.from_numpy(query[:, 0].clip(0, model_hw[1] - 1)).cuda()
        y = torch.from_numpy(query[:, 1].clip(0, model_hw[0] - 1)).cuda()

        def at_queries(key):
            return out[key][0][:, y, x].double().cpu().numpy()

        # world -> camera of frame 0. tracks_3d is in meters, the pose translation is not.
        pose = out["camera_poses"][0, 0].double().cpu().numpy()
        center = pose[:3, 3] * float(out["metric_scale"][0])
        np.savez_compressed(
            out_dir / f"{path.stem}.npz",
            point_ids=clip.point_ids,
            tracks_2d=rescale_pixels(at_queries("tracks_2d"), model_hw, image_hw),
            tracks_3d=(at_queries("tracks_3d") - center) @ pose[:3, :3],
            visibility=at_queries("visibility"),
            confidence=at_queries("tracking_confidence"),
        )
        print(f"[{num_frames}f {i}/{len(paths)}] {path.stem}: {len(x)} points", flush=True)
        del out, batch
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
