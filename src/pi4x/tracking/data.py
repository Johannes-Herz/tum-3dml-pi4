"""Track4World's tracking subsets (one .npz per clip). NumPy and Pillow only, so it runs without a GPU."""

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FOLDERS = {"pstudio": "pstudio_mini", "adt": "adt_mini", "po": "po_mini"}
CLIPS_PER_DATASET = 50

# one clip per PStudio activity: a ~30 MB pipeline test, NOT comparable with the paper
MINI_CLIPS = {
    "pstudio": [
        "basketball_4",
        "boxes_5",
        "football_1",
        "juggle_4",
        "softball_2",
        "tennis_4",
    ]
}


@dataclass
class Clip:
    images: np.ndarray  # [T,H,W,3] uint8
    tracks_2d: np.ndarray  # [T,N,2] pixels, integer = pixel center
    tracks_3d: np.ndarray  # [T,N,3] meters, in the camera of frame 0
    visible: np.ndarray  # [T,N] bool
    point_ids: np.ndarray  # [N] column of each point in the source file


def dataset_dir(data_root: Path, dataset: str) -> Path:
    return data_root / "track4world" / "evaluation" / "track" / FOLDERS[dataset]


def list_clips(data_root: Path, dataset: str, clips: str = "all") -> list[Path]:
    """Clips on disk. "mini" requires every mini clip; "all" returns whatever is there."""
    folder = dataset_dir(data_root, dataset)
    if clips == "mini":
        if dataset not in MINI_CLIPS:
            raise ValueError(f"no mini subset defined for {dataset}")
        paths = [folder / f"{name}.npz" for name in MINI_CLIPS[dataset]]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing in {folder}: {missing}")
        return paths
    paths = sorted(folder.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no clips in {folder}")
    return paths


def load_clip(path: Path, num_frames: int, with_images: bool = True) -> Clip:
    """First `num_frames` frames; keeps points visible in frame 0 and in at least 2 frames.

    Same point selection as Track4World's evaluation. N can be 0.
    """
    with np.load(path) as sample:
        jpegs = sample["images_jpeg_bytes"][:num_frames]
        points = sample["tracks_XYZ"][:num_frames].astype(np.float64)
        visible = sample["visibility"][:num_frames].astype(bool)
        intrinsics = sample["fx_fy_cx_cy"].astype(np.float64)
        # PStudio has static cameras and no extrinsics: its points already are in the frame-0 camera
        w2c = (
            sample["extrinsics_w2c"][:num_frames].astype(np.float64)
            if "extrinsics_w2c" in sample.files
            else None
        )
    if len(points) < num_frames:
        raise ValueError(f"{path.name}: {len(points)} frames, need {num_frames}")

    frames = [
        Image.open(io.BytesIO(bytes(j))) for j in jpegs[: None if with_images else 1]
    ]
    width, height = frames[0].size
    images = np.stack([np.asarray(f.convert("RGB")) for f in frames])

    depth = points[..., 2]
    tracks_2d = points[..., :2] / np.where(depth == 0, 1e-8, depth)[..., None]
    tracks_2d = tracks_2d * intrinsics[:2] + intrinsics[2:]
    inside = (tracks_2d >= 0).all(-1) & (tracks_2d <= (width - 1, height - 1)).all(-1)
    visible = visible & inside & (depth > 0)

    if w2c is not None:
        to_first = w2c[0] @ np.linalg.inv(w2c)
        points = np.einsum("tij,tnj->tni", to_first[:, :3, :3], points)
        points = points + to_first[:, None, :3, 3]

    keep = np.flatnonzero(visible[0] & (visible.sum(0) >= 2))
    return Clip(images, tracks_2d[:, keep], points[:, keep], visible[:, keep], keep)


def resize_for_model(images: np.ndarray, max_size: int = 512) -> np.ndarray:
    """Long side `max_size`, both sides multiples of 16 (same rule as pi4.io.load_images)."""
    height, width = images.shape[1:3]
    scale = max_size / max(height, width)
    size = tuple(max(16, round(s * scale / 16) * 16) for s in (width, height))
    return np.stack(
        [
            np.asarray(Image.fromarray(f).resize(size, Image.Resampling.LANCZOS))
            for f in images
        ]
    )


def rescale_pixels(xy: np.ndarray, source_hw, target_hw) -> np.ndarray:
    """Map pixel coordinates between image sizes (integer = pixel center)."""
    factor = np.array([target_hw[1] / source_hw[1], target_hw[0] / source_hw[0]])
    return (xy + 0.5) * factor - 0.5
