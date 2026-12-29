"""Sintel ground truth: cameras, depth, and the pixel correspondences they imply. NumPy only."""

from pathlib import Path

import numpy as np

TAG = 202021.25  # magic number at the start of .dpt and .cam files

# the 14 sequences used for depth and pose evaluation: do not tune anything on them
SEQUENCES = [
    "alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4", "market_2",
    "market_5", "market_6", "shaman_3", "sleeping_1", "sleeping_2", "temple_2", "temple_3",
]  # fmt: skip

# the other 9 of Sintel's 23 sequences: for development
DEV_SEQUENCES = [
    "alley_1", "bamboo_1", "bamboo_2", "mountain_1",
    # the camera stays in one place (no ATE): it turns fast in ambush_2 and hardly at all in the others
    "ambush_2", "ambush_7", "bandage_1", "bandage_2", "shaman_2",
]  # fmt: skip


def read_cam(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsics [3,3] and world-to-camera [4,4]."""
    with open(path, "rb") as f:
        if np.fromfile(f, np.float32, 1)[0] != TAG:
            raise ValueError(f"bad tag in {path}")
        K = np.fromfile(f, np.float64, 9).reshape(3, 3)
        w2c = np.vstack([np.fromfile(f, np.float64, 12).reshape(3, 4), [0, 0, 0, 1]])
    return K, w2c


def read_depth(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        if np.fromfile(f, np.float32, 1)[0] != TAG:
            raise ValueError(f"bad tag in {path}")
        width, height = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, width * height).reshape(height, width)


def load_ground_truth(root: Path, sequence: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intrinsics [T,3,3], world-to-camera [T,4,4], depth [T,H,W]. root = data/sintel/training."""
    cams = [read_cam(p) for p in sorted((root / "camdata_left" / sequence).glob("*.cam"))]
    depth = [read_depth(p) for p in sorted((root / "depth" / sequence).glob("*.dpt"))]
    if not cams or len(cams) != len(depth):
        raise FileNotFoundError(f"{sequence}: {len(cams)} cameras, {len(depth)} depth maps in {root}")
    K, w2c = zip(*cams)
    return np.stack(K), np.stack(w2c), np.stack(depth)


def static_correspondences(K, w2c, depth, query, query_xy, depth_tolerance=0.05):
    """Where pixels query_xy [N,2] of frame `query` are in every frame, if the scene did not move.

    Returns xy [T,N,2] and visible [T,N]: inside the image, and the depth map there agrees (within
    `depth_tolerance`, relative). That removes occluded points and most, but not all, moving ones.
    """
    height, width = depth.shape[1:]

    def lookup(frame_depth, xy):
        x, y = np.rint(xy).astype(int).T
        return frame_depth[y.clip(0, height - 1), x.clip(0, width - 1)]

    z = lookup(depth[query], query_xy).astype(np.float64)
    rays = np.c_[query_xy, np.ones(len(query_xy))] @ np.linalg.inv(K[query]).T
    c2w = np.linalg.inv(w2c[query])
    world = (rays * z[:, None]) @ c2w[:3, :3].T + c2w[:3, 3]

    xy, visible = [], []
    for t in range(len(depth)):
        points = world @ w2c[t, :3, :3].T + w2c[t, :3, 3]
        in_front = points[:, 2] > 1e-6
        uvw = np.where(in_front[:, None], points, 1.0) @ K[t].T
        pixel = uvw[:, :2] / uvw[:, 2:]
        # the image covers [-0.5, size - 0.5] when pixel centers are integers
        inside = in_front & ((pixel > -0.5) & (pixel < (width - 0.5, height - 0.5))).all(-1)
        observed = lookup(depth[t], np.where(inside[:, None], pixel, 0))
        xy.append(pixel)
        visible.append(inside & (np.abs(points[:, 2] - observed) < depth_tolerance * observed))
    return np.stack(xy), np.stack(visible)
