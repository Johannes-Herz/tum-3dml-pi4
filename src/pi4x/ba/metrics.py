"""Camera trajectory and depth errors. NumPy only."""

import numpy as np


def align_centers(poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """Camera centers [T,3] of `poses` [T,4,4], moved onto the true ones by the best similarity (Umeyama)."""
    source, target = poses[:, :3, 3].astype(np.float64), gt_poses[:, :3, 3].astype(np.float64)
    center = target.mean(0)
    source, target = source - source.mean(0), target - center
    U, D, Vt = np.linalg.svd(target.T @ source)
    sign = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    rotation = U @ np.diag(sign) @ Vt
    scale = (D * sign).sum() / max((source**2).sum(), 1e-12)
    return scale * source @ rotation.T + center


def center_errors(poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """Distance [T] of the camera centers after alignment. NaN if the true camera never moves.

    The alignment would then shrink every prediction to a point and call it perfect.
    """
    if np.ptp(gt_poses[:, :3, 3], axis=0).max() < 1e-6:
        return np.full(len(poses), np.nan)
    return np.linalg.norm(align_centers(poses, gt_poses) - gt_poses[:, :3, 3], axis=-1)


def ate(poses: np.ndarray, gt_poses: np.ndarray) -> float:
    """RMSE of the camera centers."""
    return float(np.sqrt((center_errors(poses, gt_poses) ** 2).mean()))


def rotation_error(poses: np.ndarray, gt_poses: np.ndarray) -> float:
    """RMSE in degrees of how much the camera turns from one frame to the next (the harness' "RPE rot").

    Needs no alignment, and also works if the camera only turns and never moves.
    """

    def turns(p):
        R = p[:, :3, :3].astype(np.float64)
        return R[:-1].transpose(0, 2, 1) @ R[1:]

    difference = turns(gt_poses).transpose(0, 2, 1) @ turns(poses)
    # angle from sine and cosine: the cosine alone is inaccurate for tiny angles
    skew = difference - difference.transpose(0, 2, 1)
    sine = np.linalg.norm(np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], -1), axis=-1) / 2
    cosine = (np.trace(difference, axis1=1, axis2=2) - 1) / 2
    return float(np.sqrt((np.degrees(np.arctan2(sine, cosine)) ** 2).mean()))


def abs_rel(depth: np.ndarray, gt_depth: np.ndarray, max_depth: float = 70.0) -> float:
    """Mean relative depth error of a video [T,H,W] after ONE median scale for all frames.

    Simpler than the Pi3 harness (which fits scale and shift): use it to compare variants, not with papers.
    """
    valid = (gt_depth > 0) & (gt_depth < max_depth) & np.isfinite(depth) & (depth > 0)
    depth, gt_depth = depth[valid].astype(np.float64), gt_depth[valid].astype(np.float64)
    if len(depth) == 0:
        return float("nan")
    return float((np.abs(depth * np.median(gt_depth / depth) - gt_depth) / gt_depth).mean())
