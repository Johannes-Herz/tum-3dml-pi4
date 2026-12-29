"""Camera trajectory error. NumPy only."""

import numpy as np


def ate(poses: np.ndarray, gt_poses: np.ndarray) -> float:
    """RMSE of the camera centers [T,4,4] after the best similarity transform (Umeyama)."""
    source, target = poses[:, :3, 3].astype(np.float64), gt_poses[:, :3, 3].astype(np.float64)
    source, target = source - source.mean(0), target - target.mean(0)
    U, D, Vt = np.linalg.svd(target.T @ source)
    sign = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    rotation = U @ np.diag(sign) @ Vt
    scale = (D * sign).sum() / max((source**2).sum(), 1e-12)
    return float(np.sqrt(((scale * source @ rotation.T - target) ** 2).sum(-1).mean()))
