"""Bundle adjustment: refine camera poses and 3D landmarks with Levenberg-Marquardt.

T = cameras, N = landmarks. Every landmark/camera pair gives a residual of 3 numbers:
    (u - u_observed, v - v_observed) / pixel_sigma      reprojection error
    (z - z_prior) / (depth_sigma * z_prior)             relative depth error (optional)

Poses are updated on the left of world-to-camera, P_cam <- exp(xi) P_cam, xi = (translation, rotation).
"""

from dataclasses import dataclass

import torch

MIN_DEPTH = 1e-6


@dataclass
class BAResult:
    camera_poses: torch.Tensor  # [T,4,4] camera-to-world
    landmarks: torch.Tensor  # [N,3] world
    costs: list[float]  # initial cost, then the cost after every accepted step
    converged: bool


def skew(v: torch.Tensor) -> torch.Tensor:
    """[...,3] -> [...,3,3] with skew(a) @ b = a x b."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).unflatten(-1, (3, 3))


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """[...,6] (translation, rotation) -> [...,4,4]."""
    twist = xi.new_zeros(*xi.shape[:-1], 4, 4)
    twist[..., :3, :3] = skew(xi[..., 3:])
    twist[..., :3, 3] = xi[..., :3]
    return torch.linalg.matrix_exp(twist)


def to_camera(w2c: torch.Tensor, landmarks: torch.Tensor) -> torch.Tensor:
    """[T,4,4], [N,3] -> [T,N,3]."""
    return torch.einsum("tij,nj->tni", w2c[:, :3, :3], landmarks) + w2c[:, None, :3, 3]


def project(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Camera points [T,N,3] -> pixels [T,N,2]. intrinsics [3,3] or [T,3,3]."""
    uvw = points @ intrinsics.mT
    return uvw[..., :2] / uvw[..., 2:]


def compute_residuals(points, intrinsics, observations, mask, depths, pixel_sigma, depth_sigma):
    """Camera points [T,N,3] -> residuals [T,N,3]; 0 where there is no observation."""
    pixel = (project(points, intrinsics) - observations) / pixel_sigma
    if depths is None:
        depth = torch.zeros_like(points[..., 2])
    else:
        depth = (points[..., 2] - depths) / (depth_sigma * depths)
    return torch.where(mask[..., None], torch.cat([pixel, depth[..., None]], dim=-1), 0.0)


def compute_jacobians(points, rotations, intrinsics, mask, depths, pixel_sigma, depth_sigma):
    """d residual / d pose [T,N,3,6] and d residual / d landmark [T,N,3,3]."""
    x, y, z = points.unbind(-1)
    fx, fy = intrinsics[..., 0, 0, None], intrinsics[..., 1, 1, None]  # [1] or [T,1]
    zero = torch.zeros_like(z)
    dz = zero if depths is None else 1 / (depth_sigma * depths)
    d_point = torch.stack(
        [
            torch.stack([fx / z, zero, -fx * x / z**2], dim=-1) / pixel_sigma,
            torch.stack([zero, fy / z, -fy * y / z**2], dim=-1) / pixel_sigma,
            torch.stack([zero, zero, dz], dim=-1),
        ],
        dim=-2,
    )
    d_point = torch.where(mask[..., None, None], d_point, 0.0)
    # exp(xi) P = P + translation + rotation x P  ->  dP/dxi = [I | -skew(P)]
    j_pose = torch.cat([d_point, -d_point @ skew(points)], dim=-1)
    j_landmark = d_point @ rotations[:, None]
    return j_pose, j_landmark


def huber(residuals: torch.Tensor, delta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Total robust cost, and the weight [T,N,3] of every residual. Pixel and depth part separately."""
    norms = torch.stack([residuals[..., :2].norm(dim=-1), residuals[..., 2].abs()], dim=-1)
    cost = torch.where(norms <= delta, 0.5 * norms**2, delta * (norms - 0.5 * delta)).sum()
    weights = delta / norms.clamp_min(delta)
    return cost, weights[..., [0, 0, 1]]


def solve_schur(j_pose, j_landmark, residuals, weights, damping, free):
    """One damped Gauss-Newton step (H + damping * diag H) delta = -g, for `free` cameras [T] bool.

    H = [[U, W], [W^T, V]]. V (landmarks) is block diagonal, so the landmarks can be eliminated:
    first solve the small system S = U - W V^-1 W^T for the cameras, then get the landmarks from it.
    """
    j_pose = j_pose[free]
    weighted_pose = j_pose * weights[free][..., None]
    weighted_landmark = j_landmark * weights[..., None]
    U = torch.einsum("tnki,tnkj->tij", weighted_pose, j_pose)
    V = torch.einsum("tnki,tnkj->nij", weighted_landmark, j_landmark)
    W = torch.einsum("tnki,tnkj->tnij", weighted_pose, j_landmark[free])
    g_pose = torch.einsum("tnki,tnk->ti", weighted_pose, residuals[free])
    g_landmark = torch.einsum("tnki,tnk->ni", weighted_landmark, residuals)

    def damp(H):  # the constant keeps blocks without any information invertible
        diagonal = H.diagonal(dim1=-2, dim2=-1)
        return H + torch.diag_embed(damping * diagonal + 1e-9)

    cameras, landmarks = W.shape[:2]
    V_inv = torch.linalg.inv(damp(V))
    W_flat = W.permute(0, 2, 1, 3).reshape(6 * cameras, 3 * landmarks)
    WV_flat = (W @ V_inv).permute(0, 2, 1, 3).reshape(6 * cameras, 3 * landmarks)
    S = torch.block_diag(*damp(U)) - WV_flat @ W_flat.T
    delta_pose = torch.linalg.solve(S, WV_flat @ g_landmark.reshape(-1) - g_pose.reshape(-1))
    rhs = g_landmark + (W_flat.T @ delta_pose).reshape(landmarks, 3)
    delta_landmark = -(V_inv @ rhs[..., None])[..., 0]
    return delta_pose.reshape(cameras, 6), delta_landmark


def bundle_adjustment(
    camera_poses: torch.Tensor,
    landmarks: torch.Tensor,
    observations: torch.Tensor,
    mask: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor | None = None,
    *,
    pixel_sigma: float = 1.0,
    depth_sigma: float = 0.1,
    huber_delta: float = 1.5,
    fixed_frame: int = 0,
    min_observations: int = 10,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
) -> BAResult:
    """
    Args:
        camera_poses: [T,4,4] camera-to-world
        landmarks:    [N,3] world
        observations: [T,N,2] pixel (u, v) of each landmark in each camera
        mask:         [T,N] which observations are valid
        intrinsics:   [3,3] or one per camera [T,3,3]; kept fixed
        depths:       [T,N] predicted depth of each landmark in each camera. Fixes the global scale and
                      landmarks with little parallax. None: reprojection only, the scale is then free.
        fixed_frame:  this camera does not move (otherwise the whole scene could)
        min_observations: cameras with fewer observations keep their pose
    """
    dtype = landmarks.dtype
    camera_poses, landmarks, observations, intrinsics = (
        x.double() for x in (camera_poses, landmarks, observations, intrinsics)
    )
    w2c = torch.linalg.inv(camera_poses)
    if depths is not None:
        depths = depths.double()
        mask = mask & torch.isfinite(depths) & (depths > MIN_DEPTH)
        depths = torch.where(mask, depths, 1.0)
    mask = mask & (to_camera(w2c, landmarks)[..., 2] > MIN_DEPTH)
    free = mask.sum(dim=1) >= min_observations
    free[fixed_frame] = False

    def evaluate(w2c, landmarks):
        points = to_camera(w2c, landmarks)
        residuals = compute_residuals(
            points, intrinsics, observations, mask, depths, pixel_sigma, depth_sigma
        )
        cost, weights = huber(residuals, huber_delta)
        if (mask & (points[..., 2] <= MIN_DEPTH)).any():  # a landmark moved behind a camera
            cost = cost.new_tensor(float("inf"))
        return points, residuals, weights, cost

    points, residuals, weights, cost = evaluate(w2c, landmarks)
    costs, converged = [float(cost)], False
    damping = 1e-3
    for _ in range(max_iterations if free.any() else 0):
        j_pose, j_landmark = compute_jacobians(
            points, w2c[:, :3, :3], intrinsics, mask, depths, pixel_sigma, depth_sigma
        )
        accepted = False
        while not accepted and damping < 1e8:
            delta_pose, delta_landmark = solve_schur(
                j_pose, j_landmark, residuals, weights, damping, free
            )
            new_w2c = w2c.clone()
            new_w2c[free] = se3_exp(delta_pose) @ w2c[free]
            new_landmarks = landmarks + delta_landmark
            candidate = evaluate(new_w2c, new_landmarks)
            accepted = bool(candidate[-1] < cost)  # False for NaN
            damping = max(damping / 10, 1e-9) if accepted else damping * 10
        if not accepted:  # not even a tiny step helps: at a minimum
            converged = True
            break
        w2c, landmarks = new_w2c, new_landmarks
        points, residuals, weights, cost = candidate
        costs.append(float(cost))
        if costs[-2] - costs[-1] <= tolerance * costs[-2]:
            converged = True
            break

    refined = camera_poses.clone()
    refined[free] = torch.linalg.inv(w2c[free])
    return BAResult(refined.to(dtype), landmarks.to(dtype), costs, converged)
