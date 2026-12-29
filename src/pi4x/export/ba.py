"""Bundle-adjustment runs for the viewer.

The evaluation only keeps final poses. The solver is fast and gives the same result every time, so it is
simply run again here (CPU, seconds) and every step is kept.
"""

import inspect
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..ba import BAConfig, BAProblem, BAResult, build_problem, bundle_adjustment
from ..ba.problem import estimate_intrinsics
from ..datasets.sintel import load_ground_truth
from ..models import CachedPi4
from ..tracking.data import resize_for_model
from .scene import Run, Sequence

# the BAConfig values that the solver takes (the others choose the landmarks)
SOLVER_SETTINGS = [f.name for f in fields(BAConfig) if f.name in inspect.signature(bundle_adjustment).parameters]


def load_images(data: Path, name: str) -> np.ndarray:
    files = sorted((data / "final" / name).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no images in {data / 'final' / name}")
    return resize_for_model(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]))


def load_saved(name: str, data: Path, outputs: Path) -> tuple[Sequence, BAProblem]:
    """From outputs/pi4x-ba/inspect (poses and BA problem) and outputs/pi4/videodepth (depth maps)."""
    images = load_images(data, name)
    with np.load(outputs / "pi4x-ba" / "inspect" / f"{name}.npz") as saved:
        d = {key: saved[key] for key in saved.files}
    depth = np.stack([np.load(f) for f in sorted((outputs / "pi4" / "videodepth" / "sintel" / name).glob("frame_*.npy"))])
    if not len(images) == len(depth) == len(d["camera_poses"]) or images.shape[1:3] != depth.shape[1:]:
        raise ValueError(f"{name}: images {images.shape}, depth {depth.shape}, {len(d['camera_poses'])} cameras")
    v, u = np.mgrid[: depth.shape[1], : depth.shape[2]]
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).astype(np.float64)
    rays = np.einsum("tij,hwj->thwi", np.linalg.inv(d["intrinsics"]), pixels)
    sequence = Sequence(
        name, images, (rays * depth[..., None]).astype(np.float32), d["camera_poses"], d["gt_poses"], d["intrinsics"]
    )
    return sequence, BAProblem(*(torch.from_numpy(d[k]) for k in ("landmarks", "observations", "mask", "depths")))


def load_cached(name: str, data: Path, cache: CachedPi4, config: BAConfig) -> tuple[Sequence, BAProblem]:
    """From outputs/cache/pi4 (see CachedPi4). Has confidence and motion masks too."""
    images = load_images(data, name)
    batch = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().div(255)[None]
    predictions = cache.predict(batch)
    first = {key: value[0].float() for key, value in predictions[0].items() if key != "query_frame"}
    intrinsics = estimate_intrinsics(first["local_points"], first["confidence"], config.confidence)
    sequence = Sequence(
        name, images, first["local_points"].numpy(), first["camera_poses"].numpy(),
        np.linalg.inv(load_ground_truth(data, name)[1]), intrinsics.numpy(),
        first["confidence"].numpy(), first["dynamic_mask"].numpy(),
    )  # fmt: skip
    return sequence, build_problem(predictions, config)


def ba_run(name: str, config: BAConfig, sequence: Sequence, problem: BAProblem) -> Run:
    """Run one variant and keep every step."""
    count = len(problem.landmarks)
    if count < config.min_landmarks:
        reason = f"only {count} usable landmarks, at least {config.min_landmarks} are needed"
        return Run(name, sequence.poses[None], skipped=reason)
    steps: list[BAResult] = []
    result = bundle_adjustment(
        torch.from_numpy(sequence.poses), problem.landmarks, problem.observations, problem.mask,
        torch.from_numpy(sequence.intrinsics), problem.depths,
        **{key: getattr(config, key) for key in SOLVER_SETTINGS}, on_step=steps.append,
    )  # fmt: skip
    frames = len(sequence.poses)
    correction = [
        torch.stack([s.depth_scale, s.depth_shift, torch.full((frames,), s.focal_factor)], dim=-1) for s in steps
    ]
    extra = {
        "arrays": {"landmarks": torch.stack([s.landmarks for s in steps]).numpy()},
        "costs": result.costs,
        "converged": result.converged,
        "settings": {key: getattr(config, key) for key in SOLVER_SETTINGS},
    }
    return Run(
        name, torch.stack([s.camera_poses for s in steps]).numpy(), torch.stack(correction).numpy(), extras={"ba": extra}
    )


def shared_arrays(problem: BAProblem) -> dict[str, np.ndarray]:
    """What all variants have in common."""
    return {"observations": problem.observations.numpy(), "mask": problem.mask.numpy()}
