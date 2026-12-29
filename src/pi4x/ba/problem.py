"""Turn pi4's output into a bundle-adjustment problem, and write the result back.

Pixels are integer-centered (u, v) at the model's resolution. Everything is in pi4's native scale.
"""

from dataclasses import dataclass

import torch

from .solver import BAResult, bundle_adjustment


@dataclass
class BAConfig:
    # which pixels to trust (probabilities)
    confidence: float = 0.5
    visibility: float = 0.5
    tracking_confidence: float = 0.5
    dynamic: float = 0.5  # drop pixels that are more likely moving than this
    # problem size
    landmarks_per_query: int = 1000
    min_views: int = 3
    min_landmarks: int = 50  # fewer: keep pi4's poses
    # what to optimize besides poses and landmarks, and whether to hold the poses near pi4's
    pose_prior: bool = False
    refine_focal: bool = False
    refine_depth: bool = False
    # how far things may move from pi4's prediction (only used if switched on above)
    center_sigma: float = 0.02  # camera center, relative to the median scene depth
    rotation_sigma: float = 0.02  # rad
    focal_sigma: float = 0.1  # relative
    depth_scale_sigma: float = 0.1  # relative
    # solver
    pixel_sigma: float = 1.0
    depth_sigma: float = 0.1  # how far (relative) a landmark may move from pi4's depth
    huber_delta: float = 1.5
    max_iterations: int = 50


@dataclass
class BAProblem:
    landmarks: torch.Tensor  # [N,3] world
    observations: torch.Tensor  # [T,N,2]
    mask: torch.Tensor  # [T,N]
    depths: torch.Tensor  # [T,N] pi4's depth at each observation


def fit_pinhole(points: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Least-squares camera [3,3] for camera points [N,3] at pixels u, v: u = fx X/Z + cx, v = fy Y/Z + cy."""
    points = points.double()
    K = torch.eye(3, dtype=torch.float64, device=points.device)
    for axis, pixels in enumerate((u, v)):
        A = torch.stack([points[:, axis] / points[:, 2], torch.ones_like(points[:, 2])], dim=-1)
        focal, center = torch.linalg.lstsq(A, pixels.double()[:, None]).solution[:, 0]
        K[axis, axis], K[axis, 2] = focal, center
    return K


def estimate_intrinsics(
    local_points: torch.Tensor,
    confidence: torch.Tensor,
    threshold: float = 0.5,
    zoom_ratio: float = 1.1,
    max_points: int = 100_000,
) -> torch.Tensor:
    """Pinhole intrinsics [T,3,3] from pi4's local_points [T,H,W,3]. Assumes no lens distortion.

    All frames share one camera (more stable), unless the focal lengths fitted per frame differ by more
    than `zoom_ratio` (max / min): then the camera zooms and every frame keeps its own.
    """
    valid = torch.isfinite(local_points).all(-1) & (local_points[..., 2] > 1e-6)
    confident = valid & (confidence > threshold)
    if confident.sum() < 100:  # nothing is confident: use every valid point
        confident = valid

    def fit(mask):
        t, v, u = torch.nonzero(mask, as_tuple=True)
        step = max(1, len(t) // max_points)
        t, v, u = t[::step], v[::step], u[::step]
        return fit_pinhole(local_points[t, v, u], u, v)

    shared = fit(confident)
    per_frame = []
    for t in range(len(local_points)):
        only_t = torch.zeros_like(confident)
        only_t[t] = confident[t]
        per_frame.append(fit(only_t) if confident[t].sum() >= 100 else shared)
    per_frame = torch.stack(per_frame)
    focals = per_frame[:, 0, 0]
    zooms = focals.max() / focals.min() > zoom_ratio
    return per_frame if zooms else shared.expand(len(local_points), 3, 3)


def extract_landmarks(local_points, camera_pose, dynamic_mask, confidence, config: BAConfig):
    """Random reliable, static pixels of the query frame.

    local_points [H,W,3], camera_pose [4,4], dynamic_mask and confidence [H,W]
    -> landmarks [N,3] in world coordinates, query_uv [N,2] integer pixels
    """
    valid = (
        (confidence > config.confidence)
        & (dynamic_mask < config.dynamic)
        & torch.isfinite(local_points).all(-1)
        & (local_points[..., 2] > 1e-6)
    )
    v, u = torch.nonzero(valid, as_tuple=True)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(0))
    pick = order[: config.landmarks_per_query].to(u.device)
    u, v = u[pick], v[pick]
    landmarks = local_points[v, u] @ camera_pose[:3, :3].T + camera_pose[:3, 3]
    return landmarks, torch.stack([u, v], dim=-1)


def extract_observations(prediction: dict, query_uv: torch.Tensor, config: BAConfig):
    """Where each query pixel is seen in every frame -> observations [T,N,2], mask [T,N], depths [T,N]."""
    u, v = query_uv.unbind(-1)
    tracks = prediction["tracks_2d"][0][:, v, u]
    frames, height, width = prediction["confidence"].shape[1:]

    limit = tracks.new_tensor([width - 1, height - 1])
    inside = torch.isfinite(tracks).all(-1) & ((tracks >= 0) & (tracks <= limit)).all(-1)
    x, y = torch.where(inside[..., None], tracks, 0.0).round().long().unbind(-1)
    t = torch.arange(frames, device=x.device)[:, None]
    depths = prediction["local_points"][0][t, y, x, 2]
    mask = (
        inside
        & (prediction["visibility"][0][:, v, u] > config.visibility)
        & (prediction["tracking_confidence"][0][:, v, u] > config.tracking_confidence)
        # the target pixel has to be static and reliable too
        & (prediction["dynamic_mask"][0][t, y, x] < config.dynamic)
        & (prediction["confidence"][0][t, y, x] > config.confidence)
        & torch.isfinite(depths)
        & (depths > 1e-6)
    )
    observations = torch.where(inside[..., None], tracks, 0.0)

    query = int(prediction["query_frame"][0])  # in the query frame the position is known exactly
    observations[query] = query_uv.to(observations.dtype)
    mask[query] = True
    depths[query] = prediction["local_points"][0][query, v, u, 2]
    return observations, mask, depths


def build_problem(predictions: list[dict], config: BAConfig) -> BAProblem:
    """Combine the tracks of several forward passes (same images, different query_frame)."""
    parts = []
    for prediction in predictions:
        query = int(prediction["query_frame"][0])
        landmarks, query_uv = extract_landmarks(
            prediction["local_points"][0, query],
            prediction["camera_poses"][0, query],
            prediction["dynamic_mask"][0, query],
            prediction["confidence"][0, query],
            config,
        )
        observations, mask, depths = extract_observations(prediction, query_uv, config)
        keep = mask.sum(0) >= config.min_views
        parts.append((landmarks[keep], observations[:, keep], mask[:, keep], depths[:, keep]))
    landmarks, *rest = zip(*parts)
    return BAProblem(torch.cat(landmarks), *(torch.cat(x, dim=1) for x in rest))


def correct_points(local_points: torch.Tensor, result: BAResult) -> torch.Tensor:
    """Apply the refined depth scale + shift and focal length to local_points [T,H,W,3].

    A pixel's ray is (x/z, y/z) = (pixel - center) / focal, so a longer focal length narrows it.
    """
    scale, shift = result.depth_scale[:, None, None], result.depth_shift[:, None, None]
    z = local_points[..., 2]
    # a negative shift must not push near points through the camera
    new_z = torch.maximum(scale * z + shift, 0.1 * z)
    rays = local_points[..., :2] / z[..., None] / result.focal_factor
    corrected = torch.cat([rays * new_z[..., None], new_z[..., None]], dim=-1)
    return torch.where((z > 1e-6)[..., None], corrected, local_points)


def refine(
    predictions: list[dict], config: BAConfig | None = None
) -> tuple[dict, BAProblem, BAResult | None]:
    """Refine pi4's camera poses, and optionally its focal length and depth. Only batch size 1.

    predictions: outputs of model(images, query_frame=q) for one or more q, on the same images.
    Returns the first prediction's geometry with new `camera_poses` (and `local_points`, if focal length or
    depth are refined), the problem, and the solver result.
    The result is None if there were too few landmarks; the poses are then pi4's own.
    Tracks are left out of the returned dict: `tracks_3d` would no longer match the new poses.
    """
    config = config or BAConfig()
    first = predictions[0]
    if first["local_points"].shape[0] != 1:
        raise ValueError("bundle adjustment supports batch size 1")
    refined = {
        key: first[key] for key in ("local_points", "camera_poses", "metric_scale", "confidence")
    }
    problem = build_problem(predictions, config)
    if len(problem.landmarks) < config.min_landmarks:
        return refined, problem, None
    result = bundle_adjustment(
        first["camera_poses"][0],
        problem.landmarks,
        problem.observations,
        problem.mask,
        estimate_intrinsics(first["local_points"][0], first["confidence"][0], config.confidence),
        problem.depths,
        pose_prior=config.pose_prior,
        refine_focal=config.refine_focal,
        refine_depth=config.refine_depth,
        center_sigma=config.center_sigma,
        rotation_sigma=config.rotation_sigma,
        focal_sigma=config.focal_sigma,
        depth_scale_sigma=config.depth_scale_sigma,
        pixel_sigma=config.pixel_sigma,
        depth_sigma=config.depth_sigma,
        huber_delta=config.huber_delta,
        max_iterations=config.max_iterations,
    )
    refined["camera_poses"] = result.camera_poses[None]
    if config.refine_focal or config.refine_depth:
        refined["local_points"] = correct_points(first["local_points"][0], result)[None]
    return refined, problem, result
