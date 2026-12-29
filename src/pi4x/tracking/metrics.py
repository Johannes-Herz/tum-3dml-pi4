"""2D and 3D point-tracking metrics: APD and AJ, as in TAP-Vid / TAPVid-3D. NumPy only.

Shapes: tracks [T,N,2 or 3], visibility [T,N] bool. Scores are percentages. A non-finite prediction
(pi4 returns NaN when a track leaves the image) is never within a threshold.
"""

import numpy as np

THRESHOLDS_2D = (1.0, 2.0, 4.0, 8.0, 16.0)  # pixels
THRESHOLDS_3D = (0.01, 0.04, 0.16, 0.64, 2.56)  # meters


def apd_aj(pred, gt, pred_visible, gt_visible, thresholds) -> tuple[float, float]:
    """APD: share of GT-visible points within a threshold (ignores predicted visibility).
    AJ: TP / (GT-visible + FP), where a visible prediction is TP if the GT is visible and close, else FP.
    Both are averaged over the thresholds."""
    n_visible = gt_visible.sum()
    if n_visible == 0:
        raise ValueError("no visible ground-truth points")
    distance = np.linalg.norm(pred - gt, axis=-1)
    apd, aj = [], []
    for threshold in thresholds:
        correct = (distance < threshold) & gt_visible  # NaN compares False
        true_pos = (correct & pred_visible).sum()
        false_pos = (~correct & pred_visible).sum()
        apd.append(correct.sum() / n_visible)
        aj.append(true_pos / (n_visible + false_pos))
    return 100 * float(np.mean(apd)), 100 * float(np.mean(aj))


def fit_scale_shift(source, target, max_points: int = 2000) -> tuple[float, np.ndarray]:
    """Scale s and 3D shift t minimizing the L1 error |s * source + t - target|, for points [M,3].

    As in Track4World: every point is tried as an anchor that is matched exactly. That fixes t, and the
    best s is then a weighted median. The anchor with the lowest error wins. Robust to outliers.
    """
    if len(source) == 0:
        raise ValueError("no points to align")
    if len(source) > max_points:
        pick = np.linspace(0, len(source) - 1, max_points).round().astype(int)
        source, target = source[pick], target[pick]
    best = (np.inf, 1.0, 0)
    for start in range(0, len(source), 128):
        anchors = np.arange(start, min(start + 128, len(source)))
        x = (source[None] - source[anchors, None]).reshape(len(anchors), -1)
        y = (target[None] - target[anchors, None]).reshape(len(anchors), -1)
        weight = np.abs(x)
        ratio = np.divide(y, x, out=np.zeros_like(y), where=weight > 0)
        order = np.argsort(ratio, axis=1)
        cumulative = np.cumsum(np.take_along_axis(weight, order, 1), axis=1)
        middle = (cumulative < cumulative[:, -1:] / 2).sum(1, keepdims=True)
        scale = np.take_along_axis(ratio, np.take_along_axis(order, middle, 1), 1)
        error = np.abs(scale * x - y).sum(1)
        i = int(error.argmin())
        if error[i] < best[0]:
            best = (error[i], float(scale[i, 0]), int(anchors[i]))
    _, scale, anchor = best
    return scale, target[anchor] - scale * source[anchor]


def align_3d(pred, gt, pred_visible, gt_visible, fit_on: str = "visible") -> np.ndarray:
    """Scale + shift fitted on GT-visible points (the paper), then median rescaling (TAPVid-3D).

    fit_on="occluded" reproduces Track4World's released code, which selects the occluded points.
    """
    finite = np.isfinite(pred).all(-1)
    chosen = (gt_visible if fit_on == "visible" else ~gt_visible) & finite
    if not chosen.any():
        chosen = finite
    if not chosen.any():
        return pred
    scale, shift = fit_scale_shift(pred[chosen], gt[chosen])
    pred = scale * pred + shift
    both = gt_visible & pred_visible & finite
    if both.any():
        pred_norm = np.median(np.linalg.norm(pred[both], axis=-1))
        pred = pred * np.median(np.linalg.norm(gt[both], axis=-1)) / max(pred_norm, 1e-12)
    return pred


def score_clip(pred_2d, pred_3d, pred_visible, clip, image_hw, fit_on="visible") -> dict[str, float]:
    """All scores of one clip. pred_2d is in the pixels of the clip's own images (size image_hw)."""
    to_256 = 256 / np.array([image_hw[1], image_hw[0]])
    gt_2d, visible = clip.tracks_2d, clip.visible
    scores = {}
    scores["2D_APD"], scores["2D_AJ"] = apd_aj(
        pred_2d * to_256, gt_2d * to_256, pred_visible, visible, THRESHOLDS_2D
    )
    aligned = align_3d(pred_3d, clip.tracks_3d, pred_visible, visible, fit_on)
    scores["3D_APD"], scores["3D_AJ"] = apd_aj(
        aligned, clip.tracks_3d, pred_visible, visible, THRESHOLDS_3D
    )
    # second convention for 2D: thresholds in pixels of the dataset's images
    scores["2D_APD_native"], scores["2D_AJ_native"] = apd_aj(
        pred_2d, gt_2d, pred_visible, visible, THRESHOLDS_2D
    )
    return scores
