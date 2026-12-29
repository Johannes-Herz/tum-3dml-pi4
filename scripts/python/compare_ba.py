"""Compare pi4 with the bundle-adjustment variants on Sintel.

    uv run python scripts/python/compare_ba.py                                  # development sequences
    uv run python scripts/python/compare_ba.py --set center_sigma=0.01 --tag tight     # try a setting
    uv run python scripts/python/compare_ba.py --per-frame --sequences alley_1  # where does it go wrong?
    uv run python scripts/python/compare_ba.py --split eval                     # only with final settings

pi4 runs once per sequence (needs a GPU) and its output is kept in outputs/cache/pi4. After that everything
is bundle adjustment only, which takes seconds.

Do not choose settings or variants on `--split eval`: those are the 14 sequences we report results on.

    tracks     median pixel error of pi4's 2D tracks                  vs ground truth
    geometry   median pixel error of pi4's depth + poses, projected   vs ground truth
    ATE        camera trajectory error (Sintel units, after a similarity transform; as in the Pi3 harness)
    rotation   error of the camera's turn from frame to frame, in degrees (the harness' "RPE rot")
    AbsRel     relative depth error after one median scale per video (NOT the harness' number)

The pixel errors are only valid for static points: moving ones are removed with pi4's dynamic mask and a depth
check, but a few can remain. Writes outputs/ba_compare/<split>/results[-tag].csv and per-frame errors (.npz).
"""

import argparse
import csv
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi4x.ba import BAConfig, refine
from pi4x.ba.metrics import abs_rel, ate, center_errors, rotation_error
from pi4x.ba.problem import estimate_intrinsics
from pi4x.ba.solver import project, to_camera
from pi4x.datasets.sintel import DEV_SEQUENCES, SEQUENCES, load_ground_truth, static_correspondences
from pi4x.models import BA_VARIANTS, CachedPi4
from pi4x.tracking.data import rescale_pixels, resize_for_model

SPLITS = {"dev": DEV_SEQUENCES, "eval": SEQUENCES}
GRID = 4  # measure pixel errors at every 4th pixel


def pixel_errors(predictions, geometry, K, gt, config, image_hw) -> dict[str, float]:
    """Median error of the tracks and of the projected geometry, over static visible points pi4 trusts."""
    height, width = geometry["confidence"].shape[2:]
    device = K.device
    v, u = torch.meshgrid(
        torch.arange(GRID // 2, height, GRID, device=device),
        torch.arange(GRID // 2, width, GRID, device=device),
        indexing="ij",
    )
    u, v = u.reshape(-1), v.reshape(-1)
    query_xy = rescale_pixels(torch.stack([u, v], -1).cpu().numpy(), (height, width), image_hw)
    poses = geometry["camera_poses"][0].double()
    errors = {"tracks": [], "geometry": []}
    for prediction in predictions:
        query = int(prediction["query_frame"][0])
        gt_xy, visible = static_correspondences(*gt, query, query_xy)
        gt_xy = torch.from_numpy(rescale_pixels(gt_xy, image_hw, (height, width))).to(device)
        tracks = prediction["tracks_2d"][0][:, v, u].double()
        local = geometry["local_points"][0, query][v, u].double()
        world = local @ poses[query, :3, :3].T + poses[query, :3, 3]
        projected = project(to_camera(torch.linalg.inv(poses), world), K)
        use = (
            torch.from_numpy(visible).to(device)
            & (prediction["visibility"][0][:, v, u] > config.visibility)
            & (prediction["tracking_confidence"][0][:, v, u] > config.tracking_confidence)
            & (prediction["dynamic_mask"][0, query, v, u] < config.dynamic)
            & (prediction["confidence"][0, query, v, u] > config.confidence)
            & torch.isfinite(tracks).all(-1)
        )
        use[query] = False
        errors["tracks"].append((tracks - gt_xy).norm(dim=-1)[use].cpu().numpy())
        errors["geometry"].append((projected - gt_xy).norm(dim=-1)[use].cpu().numpy())
    errors = {key: np.concatenate(e) for key, e in errors.items()}
    return {key: float(np.median(e)) if len(e) else float("nan") for key, e in errors.items()}


def compare(pi4: CachedPi4, sequence: str, configs: dict[str, BAConfig], data: Path, device: str):
    """One result row for pi4 and for every variant, and the per-frame camera errors."""
    gt = load_ground_truth(data, sequence)
    files = sorted((data / "final" / sequence).glob("*.png"))
    if len(files) != len(gt[0]):
        raise ValueError(f"{sequence}: {len(files)} images, {len(gt[0])} cameras")
    images = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    image_hw = images.shape[1:3]
    frames = resize_for_model(images)
    model_hw = frames.shape[1:3]
    batch = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div(255)[None].to(device)

    gt_poses = np.linalg.inv(gt[1])
    y, x = np.mgrid[: model_hw[0], : model_hw[1]]
    xy = rescale_pixels(np.stack([x, y], -1), model_hw, image_hw).round().astype(int)
    gt_depth = gt[2][:, xy[..., 1].clip(0, image_hw[0] - 1), xy[..., 0].clip(0, image_hw[1] - 1)]
    gt_focal = float(np.median(gt[0][:, 0, 0]) * model_hw[1] / image_hw[1])

    with torch.no_grad():
        predictions = pi4.predict(batch)
        rows, per_frame = [], {}
        for name, config in {"pi4": None, **configs}.items():
            start, problem, result = time.time(), None, None
            geometry = predictions[0]
            if config is not None:
                geometry, problem, result = refine(predictions, config)
            poses = geometry["camera_poses"][0].cpu().numpy()
            seconds = time.time() - start
            trust = config or BAConfig()
            K = estimate_intrinsics(
                geometry["local_points"][0], geometry["confidence"][0], trust.confidence
            )
            per_frame[name] = center_errors(poses, gt_poses)
            if problem is not None:
                per_frame["observations"] = problem.mask.sum(1).cpu().numpy()
            rows.append(
                {
                    "sequence": sequence,
                    "model": name,
                    "ate": ate(poses, gt_poses),
                    "rotation": rotation_error(poses, gt_poses),
                    "abs_rel": abs_rel(geometry["local_points"][0, ..., 2].cpu().numpy(), gt_depth),
                    **pixel_errors(predictions, geometry, K, gt, trust, image_hw),
                    "focal": float(K[:, 0, 0].median()),
                    "focal_gt": gt_focal,
                    "landmarks": len(problem.landmarks) if problem else 0,
                    "skipped": config is not None and result is None,
                    "iterations": len(result.costs) - 1 if result else 0,
                    "seconds": seconds,
                }
            )
    return rows, per_frame


def print_table(title: str, rows: list[dict], key: str, models: list[str], digits: int):
    """Sequences x models; * marks variants that kept pi4's poses because there were too few landmarks.

    "-": the score does not exist (ATE of a camera that never moves). Those are left out of the mean.
    """

    def text(value):
        return "-" if np.isnan(value) else f"{value:.{digits}f}"

    print(f"\n{title}")
    short = [m.removeprefix("pi4x-") for m in models]
    widths = [max(9, len(s) + 1) for s in short]
    print(f"{'sequence':<12}" + "".join(f"{s:>{w}}" for s, w in zip(short, widths)))
    table = {(r["sequence"], r["model"]): r for r in rows}
    sequences = list(dict.fromkeys(r["sequence"] for r in rows))
    for sequence in sequences:
        cells = [table[sequence, m] for m in models]
        print(
            f"{sequence:<12}"
            + "".join(f"{text(r[key]):>{w - 1}}{'*' if r['skipped'] else ' '}" for r, w in zip(cells, widths))
        )
    scored = [s for s in sequences if not np.isnan(table[s, models[0]][key])]
    if not scored:
        return
    means = [np.mean([table[s, m][key] for s in scored]) for m in models]
    print(f"{'mean':<12}" + "".join(f"{text(x):>{w - 1}} " for x, w in zip(means, widths)))


def parse_settings(items: list[str]) -> dict:
    types = {f.name: type(f.default) for f in fields(BAConfig)}
    settings = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in types or types[key] is bool or not value:
            raise SystemExit(f"--set {item}: use <name>=<number> with one of "
                             f"{[k for k, t in types.items() if t is not bool]}")
        settings[key] = types[key](value)
    return settings


def main(pi4: CachedPi4 | None = None, device: str | None = None, argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=list(SPLITS), default="dev")
    parser.add_argument("--sequences", nargs="+", metavar="SEQ", help="only some of the split")
    parser.add_argument("--variants", nargs="+", choices=list(BA_VARIANTS), default=list(BA_VARIANTS))
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="override BAConfig values")
    parser.add_argument("--tag", default="", help="suffix for the result files")
    parser.add_argument("--per-frame", action="store_true", help="print the camera error of every frame")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sintel" / "training")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "ba_compare")
    parser.add_argument("--weights", default="yyfz233/Pi4", help="Hugging Face id or local path")
    args = parser.parse_args(argv)
    sequences = args.sequences or SPLITS[args.split]
    if unknown := set(sequences) - set(SPLITS[args.split]):
        parser.error(f"{sorted(unknown)} not in split {args.split}: {SPLITS[args.split]}")
    if not args.data.is_dir():
        parser.error(f"no Sintel in {args.data}: bash scripts/bash/download_eval_data.sh sintel")
    settings = parse_settings(args.set)
    configs = {name: replace(BA_VARIANTS[name], **settings) for name in args.variants}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pi4 = pi4 or CachedPi4.from_pretrained(args.weights)
    out_dir = args.output / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.tag}" if args.tag else ""

    rows = []
    for sequence in sequences:
        new_rows, per_frame = compare(pi4, sequence, configs, args.data, device)
        rows += new_rows
        np.savez(out_dir / f"{sequence}{suffix}.npz", **per_frame)
        seconds = sum(r["seconds"] for r in new_rows)
        print(f"{sequence}: {len(configs)} variants in {seconds:.1f} s", flush=True)
        if args.per_frame:
            print("frame " + "".join(f"{k.removeprefix('pi4x-'):>21}" for k in per_frame))
            for t, values in enumerate(zip(*per_frame.values())):
                print(f"{t:>5} " + "".join(f"{value:>21.4g}" for value in values))

    with open(out_dir / f"results{suffix}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, [*rows[0], "settings"])
        writer.writeheader()
        writer.writerows({**r, "settings": " ".join(args.set)} for r in rows)

    print(f"\npi4 itself\n{'sequence':<12} {'tracks':>7} {'geometry':>8} | {'focal':>6} {'GT':>6} | {'landmarks':>9}")
    for r, variant in zip(rows[:: len(configs) + 1], rows[1 :: len(configs) + 1]):
        print(
            f"{r['sequence']:<12} {r['tracks']:>7.2f} {r['geometry']:>8.2f} |"
            f" {r['focal']:>6.0f} {r['focal_gt']:>6.0f} | {variant['landmarks']:>9}"
        )
    models = ["pi4", *configs]
    print_table("ATE (lower is better, * = skipped, too few landmarks, - = camera does not move)", rows, "ate", models, 4)
    print_table("Rotation error between frames in degrees (lower is better)", rows, "rotation", models, 4)
    print_table("AbsRel depth (lower is better)", rows, "abs_rel", models, 4)
    return rows


if __name__ == "__main__":
    main()
