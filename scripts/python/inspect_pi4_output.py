"""Can bundle adjustment help pi4 on Sintel? Compare its tracks with its own poses + depth (needs a GPU).

    uv run python scripts/python/inspect_pi4_output.py --sequences alley_2     # one sequence, quick
    uv run python scripts/python/inspect_pi4_output.py                         # all 14

Bundle adjustment moves the cameras until they agree with the tracks, so it can only help where the tracks
are more accurate than the poses. Columns (errors: median, in pixels at the model's resolution):

    tracks     pi4's 2D tracks              vs ground truth
    geometry   pi4's depth + poses, projected vs ground truth     <- BA can help if this is above "tracks"
    after BA   pi4's depth + refined poses  vs ground truth
    gap        pi4's tracks vs pi4's geometry (needs no ground truth)
    focal      median focal length fitted to pi4's points, and ground truth (cave_2 and sleeping_1 zoom)
    ATE        camera trajectory error, before and after BA (as in the Pi3 harness: Sintel units, Sim(3))

Ground truth comes from Sintel's depth and cameras, so it is only valid for static points. Moving points are
removed with pi4's dynamic mask and a depth check; a few can remain, hence medians.
Writes outputs/pi4x-ba/inspect/summary.csv and one small .npz per sequence with the BA problem.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi4x.ba import BAConfig, refine
from pi4x.ba.metrics import ate
from pi4x.ba.problem import estimate_intrinsics
from pi4x.ba.solver import project, to_camera
from pi4x.datasets.sintel import SEQUENCES, load_ground_truth, static_correspondences
from pi4x.tracking.data import rescale_pixels, resize_for_model

GRID = 4  # measure at every 4th pixel


def describe(prediction: dict):
    for key, value in prediction.items():
        value = value.float()
        value = value[torch.isfinite(value)]
        shape = list(prediction[key].shape)
        print(f"  {key:<20} {str(shape):<26} {value.min():10.3f} .. {value.max():.3f}")


def pixel_errors(prediction, refined_poses, K, gt, config, image_hw) -> dict[str, np.ndarray]:
    """Errors of all static, visible points that pi4 trusts, for one query frame."""
    query = int(prediction["query_frame"][0])
    frames, height, width = prediction["confidence"].shape[1:]
    device = K.device
    v, u = torch.meshgrid(
        torch.arange(GRID // 2, height, GRID, device=device),
        torch.arange(GRID // 2, width, GRID, device=device),
        indexing="ij",
    )
    u, v = u.reshape(-1), v.reshape(-1)

    query_xy = rescale_pixels(torch.stack([u, v], -1).cpu().numpy(), (height, width), image_hw)
    gt_xy, visible = static_correspondences(*gt, query, query_xy)
    gt_xy = torch.from_numpy(rescale_pixels(gt_xy, image_hw, (height, width))).to(device)

    tracks = prediction["tracks_2d"][0][:, v, u].double()
    local = prediction["local_points"][0, query][v, u].double()

    def reproject(poses):
        poses = poses.double()
        world = local @ poses[query, :3, :3].T + poses[query, :3, 3]
        return project(to_camera(torch.linalg.inv(poses), world), K)

    before, after = reproject(prediction["camera_poses"][0]), reproject(refined_poses)
    use = (
        torch.from_numpy(visible).to(device)
        & (prediction["visibility"][0][:, v, u] > config.visibility)
        & (prediction["tracking_confidence"][0][:, v, u] > config.tracking_confidence)
        & (prediction["dynamic_mask"][0, query, v, u] < config.dynamic)
        & (prediction["confidence"][0, query, v, u] > config.confidence)
        & torch.isfinite(tracks).all(-1)
    )
    use[query] = False

    def error(a, b):
        return (a - b).norm(dim=-1)[use].cpu().numpy()

    return {
        "tracks": error(tracks, gt_xy),
        "geometry": error(before, gt_xy),
        "after_ba": error(after, gt_xy),
        "gap": error(tracks, before),
    }


def inspect(model, sequence: str, data: Path, out_dir: Path, num_queries: int, device: str, verbose: bool):
    config = BAConfig()
    gt = load_ground_truth(data, sequence)
    files = sorted((data / "final" / sequence).glob("*.png"))
    if len(files) != len(gt[0]):
        raise ValueError(f"{sequence}: {len(files)} images, {len(gt[0])} cameras")
    images = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    image_hw = images.shape[1:3]
    frames = resize_for_model(images)
    batch = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div(255)[None].to(device)

    queries = np.unique(np.linspace(0, len(files) - 1, num_queries).round().astype(int))
    predictions = [model(batch, query_frame=int(q)) for q in queries]
    if verbose:
        describe(predictions[0])

    start = time.time()
    refined, problem, result = refine(predictions, config)
    poses, new_poses = predictions[0]["camera_poses"][0], refined["camera_poses"][0]
    new_poses_np = new_poses.cpu().numpy()
    seconds = time.time() - start

    K = estimate_intrinsics(
        predictions[0]["local_points"][0], predictions[0]["confidence"][0], config.confidence
    )
    parts = [pixel_errors(p, new_poses, K, gt, config, image_hw) for p in predictions]
    errors = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    median = {key: float(np.median(e)) if len(e) else float("nan") for key, e in errors.items()}

    gt_poses = np.linalg.inv(gt[1])
    np.savez_compressed(
        out_dir / f"{sequence}.npz",
        camera_poses=poses.cpu().numpy(),
        refined_poses=new_poses_np,
        gt_poses=gt_poses,
        intrinsics=K.cpu().numpy(),
        landmarks=problem.landmarks.cpu().numpy(),
        observations=problem.observations.cpu().numpy(),
        mask=problem.mask.cpu().numpy(),
        depths=problem.depths.cpu().numpy(),
    )
    return {
        "sequence": sequence,
        "frames": len(files),
        "points": len(errors["tracks"]),
        **median,
        "ate": ate(poses.cpu().numpy(), gt_poses),
        "ate_ba": ate(new_poses_np, gt_poses),
        "focal": float(K[:, 0, 0].median()),
        "focal_gt": float(np.median(gt[0][:, 0, 0]) * frames.shape[2] / image_hw[1]),
        "landmarks": len(problem.landmarks),
        "iterations": len(result.costs) - 1 if result else 0,
        "ba_seconds": seconds,
    }


HEADER = (
    f"{'sequence':<11} {'tracks':>7} {'geometry':>8} {'after BA':>8} {'gap':>6} |"
    f" {'ATE':>7} {'ATE BA':>7} | {'focal':>6} {'GT':>6} | {'landm.':>6} {'iter':>4} {'sec':>5}"
)


def format_row(r: dict) -> str:
    return (
        f"{r['sequence']:<11} {r['tracks']:>7.2f} {r['geometry']:>8.2f} {r['after_ba']:>8.2f}"
        f" {r['gap']:>6.2f} | {r['ate']:>7.4f} {r['ate_ba']:>7.4f} | {r['focal']:>6.0f}"
        f" {r['focal_gt']:>6.0f} | {r['landmarks']:>6} {r['iterations']:>4} {r['ba_seconds']:>5.1f}"
    )


def main(model, device="cuda", argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=SEQUENCES, metavar="SEQ")
    parser.add_argument("--queries", type=int, default=3, help="query frames = forward passes per sequence")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sintel" / "training")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pi4x-ba" / "inspect")
    parser.add_argument("--weights", default="yyfz233/Pi4", help="Hugging Face id or local path")
    args = parser.parse_args(argv)
    if args.queries < 1:
        parser.error("--queries must be at least 1")
    if not args.data.is_dir():
        parser.error(f"no Sintel in {args.data}: bash scripts/bash/download_eval_data.sh sintel")
    args.output.mkdir(parents=True, exist_ok=True)

    model = model(args.weights)
    rows = []
    for i, sequence in enumerate(args.sequences):
        rows.append(
            inspect(model, sequence, args.data, args.output, args.queries, device, verbose=i == 0)
        )
        if i == 0:
            print("\n" + HEADER)
        print(format_row(rows[-1]), flush=True)

    with open(args.output / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    better = sum(r["tracks"] < r["geometry"] for r in rows)
    improved = sum(r["ate_ba"] < r["ate"] for r in rows)
    print(f"\ntracks more accurate than geometry: {better}/{len(rows)} sequences")
    print(f"ATE improved by BA: {improved}/{len(rows)} sequences, mean "
          f"{np.mean([r['ate'] for r in rows]):.4f} -> {np.mean([r['ate_ba'] for r in rows]):.4f}")
    return rows


def load_pi4(weights):
    from pi4 import Pi4

    return Pi4.from_pretrained(weights).cuda().eval()


if __name__ == "__main__":
    main(load_pi4)
