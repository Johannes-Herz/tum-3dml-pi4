"""One sequence for the viewer: images, pi4's point cloud, ground truth and the runs to compare.

Folder layout (binary files as in pi4's own viewer export: one file, several arrays, described in the JSON):

    scene.json          names, scores, and where every array is
    frames/000000.jpg   the images pi4 saw
    points.bin          pi4's points in CAMERA coordinates: moving a camera moves its points
    base.bin            intrinsics
    runs/<name>.bin     poses of every step, true cameras aligned to them, camera errors
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..ba.metrics import ate, center_errors, rotation_error

FORMAT = "pi4x_compare_v1"


@dataclass
class Sequence:
    """pi4's output for one video, and the truth. T frames, all cameras are camera-to-world."""

    name: str
    images: np.ndarray  # [T,H,W,3] uint8, at the model's resolution
    local_points: np.ndarray  # [T,H,W,3] in camera coordinates
    poses: np.ndarray  # [T,4,4]
    gt_poses: np.ndarray  # [T,4,4]
    intrinsics: np.ndarray  # [T,3,3]
    confidence: np.ndarray | None = None  # [T,H,W]
    dynamic: np.ndarray | None = None  # [T,H,W] probability that a pixel moves


@dataclass
class Run:
    """One result to compare. S = steps (1 if the method has none); the last step is the result."""

    name: str
    poses: np.ndarray  # [S,T,4,4]
    # points become z' = scale * z + shift, x' = x / z / focal * z' (see ba.problem.correct_points)
    correction: np.ndarray | None = None  # [S,T,3]: scale, shift, focal factor
    skipped: str = ""  # why the method left pi4's result unchanged
    extras: dict[str, dict] = field(default_factory=dict)  # layer name -> {"arrays": {}, other JSON values}


def write_bundle(folder: Path, filename: str, arrays: dict[str, np.ndarray]) -> dict:
    """Same layout as pi4.io._write_bundle (importing pi4 needs packages that only exist on Linux)."""
    path = folder / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    description = {"file": filename, "arrays": {}}
    with open(path, "wb") as f:
        for name, values in arrays.items():
            values = np.asarray(values)
            values = np.ascontiguousarray(values, dtype="|u1" if values.dtype in (bool, np.uint8) else "<f4")
            f.write(b"\0" * (-f.tell() % 4))
            description["arrays"][name] = {
                "dtype": values.dtype.str,
                "shape": list(values.shape),
                "offset": f.tell(),
                "bytes": values.nbytes,
            }
            f.write(values.tobytes())
        description["bytes"] = f.tell()
    return description


def align_poses(poses: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Move whole cameras [T,4,4] onto `target` with one similarity transform.

    Rotation from the camera orientations as well as the centers would mix units, so: centers only, as for
    the ATE. If the centers do not determine it (camera on the spot or on a line), use the orientations.
    """
    poses, target = poses.astype(np.float64), target.astype(np.float64)
    source_mean, target_mean = poses[:, :3, 3].mean(0), target[:, :3, 3].mean(0)
    source, goal = poses[:, :3, 3] - source_mean, target[:, :3, 3] - target_mean
    U, D, Vt = np.linalg.svd(goal.T @ source)
    if D[1] < 1e-3 * D[0] or D[0] < 1e-12:
        U, _, Vt = np.linalg.svd(np.einsum("tij,tkj->ik", target[:, :3, :3], poses[:, :3, :3]))
    rotation = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    moved = source @ rotation.T
    scale = (moved * goal).sum() / (moved**2).sum() if (moved**2).sum() > 1e-12 else 1.0
    aligned = poses.copy()
    aligned[:, :3, :3] = rotation @ poses[:, :3, :3]
    aligned[:, :3, 3] = scale * moved + target_mean
    return aligned


def depth_edges(z: np.ndarray, threshold: float = 0.03) -> np.ndarray:
    """Pixels [T,H,W] at a depth jump: their points float between foreground and background."""
    low, high = z.copy(), z.copy()
    for axis in (1, 2):
        for shift in (-1, 1):
            neighbour = np.roll(z, shift, axis)
            border = [slice(None)] * 3
            border[axis] = 0 if shift == 1 else -1
            neighbour[tuple(border)] = z[tuple(border)]
            low, high = np.minimum(low, neighbour), np.maximum(high, neighbour)
    return ~(high - low < threshold * z)  # also true for NaN


def sample_points(sequence: Sequence, per_frame: int) -> tuple[dict[str, np.ndarray], list[int]]:
    """Random pixels of every frame, without depth edges -> arrays [P,...] and the points per frame."""
    z = sequence.local_points[..., 2]
    usable = np.isfinite(sequence.local_points).all(-1) & (z > 1e-6)
    usable &= ~depth_edges(np.where(usable, z, np.nan))
    rng = np.random.default_rng(0)
    parts, counts = [], []
    for t, mask in enumerate(usable):
        pick = np.flatnonzero(mask)
        pick = np.sort(rng.choice(pick, min(per_frame, len(pick)), replace=False))
        part = {
            "position": sequence.local_points[t].reshape(-1, 3)[pick],
            "color": sequence.images[t].reshape(-1, 3)[pick],
        }
        if sequence.confidence is not None:
            part["confidence"] = sequence.confidence[t].reshape(-1)[pick]
        if sequence.dynamic is not None:
            part["moving"] = sequence.dynamic[t].reshape(-1)[pick] >= 0.5
        parts.append(part)
        counts.append(len(pick))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}, counts


def number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None  # JSON has no NaN


def export_sequence(
    folder: Path, sequence: Sequence, runs: list[Run], dataset: str, shared: dict[str, dict] | None = None,
    points_per_frame: int = 30_000,
) -> dict:
    """Write one folder. `shared`: arrays of a layer that all its runs have in common, like the BA problem."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.json").unlink(missing_ok=True)  # written last: an interrupted export is not listed
    (folder / "frames").mkdir(exist_ok=True)
    frames = []
    for t, image in enumerate(sequence.images):
        frames.append(f"frames/{t:06d}.jpg")
        Image.fromarray(image).save(folder / frames[-1], quality=90)

    points, counts = sample_points(sequence, points_per_frame)
    height, width = sequence.images.shape[1:3]
    gt = sequence.gt_poses
    described = []
    for run in [Run("pi4", sequence.poses[None]), *runs]:
        steps = len(run.poses)
        correction = run.correction
        if correction is None:
            correction = np.tile([1.0, 0.0, 1.0], (steps, len(gt), 1))
        arrays = {
            "poses": run.poses,
            "correction": correction,
            # true cameras, aligned to this step (as for the ATE)
            "gt": np.stack([align_poses(gt, p) for p in run.poses]),
            "center_errors": np.stack([center_errors(p, gt) for p in run.poses]),
        }
        described.append(
            {
                "name": run.name,
                "skipped": run.skipped,
                "steps": steps,
                "ate": [number(ate(p, gt)) for p in run.poses],
                "rotation": [number(rotation_error(p, gt)) for p in run.poses],
                "data": write_bundle(folder, f"runs/{run.name}.bin", arrays),
                "extras": {
                    layer: {**extra, "arrays": write_bundle(folder, f"runs/{run.name}.{layer}.bin", extra["arrays"])}
                    for layer, extra in run.extras.items()
                },
            }
        )
    scene = {
        "format": FORMAT,
        "dataset": dataset,
        "sequence": sequence.name,
        "image_size": [width, height],
        "frames": frames,
        "points": {**write_bundle(folder, "points.bin", points), "counts": counts},
        "base": write_bundle(folder, "base.bin", {"intrinsics": sequence.intrinsics}),
        "shared": {layer: write_bundle(folder, f"{layer}.bin", arrays) for layer, arrays in (shared or {}).items()},
        "runs": described,
    }
    (folder / "scene.json").write_text(json.dumps(scene, allow_nan=False), encoding="utf-8")
    return scene
