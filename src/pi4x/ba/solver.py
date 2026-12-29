"""Bundle adjustment: refine camera poses and 3D landmarks with Levenberg-Marquardt.

T = cameras, N = landmarks. Every landmark/camera pair gives a residual of 3 numbers:
    (u - u_observed, v - v_observed) / pixel_sigma        reprojection error
    (z - (scale * d + shift)) / (depth_sigma * d)         relative error to the predicted depth d (optional)

Always optimized: poses and landmarks. Optional: one factor on the focal length, and scale + shift of the
predicted depth per camera. Priors keep the optional unknowns (and, if wanted, the poses) near their start.

Poses are updated on the left of world-to-camera, P_cam <- exp(xi) P_cam, xi = (translation, rotation).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

MIN_DEPTH = 1e-6
CAMERA_PARAMS = 8  # xi (6), depth scale, depth shift


@dataclass
class BAResult:
    camera_poses: torch.Tensor  # [T,4,4] camera-to-world
    landmarks: torch.Tensor  # [N,3] world
    focal_factor: float  # refined focal length / input focal length
    depth_scale: torch.Tensor  # [T] corrected depth = scale * depth + shift
    depth_shift: torch.Tensor  # [T]
    costs: list[float]  # initial cost, then the cost after every accepted step
    converged: bool


@dataclass
class State:
    """The unknowns."""

    w2c: torch.Tensor  # [T,4,4]
    landmarks: torch.Tensor  # [N,3]
    log_focal: torch.Tensor  # [] log of the focal factor
    depth_scale: torch.Tensor  # [T]
    depth_shift: torch.Tensor  # [T] in units of `depth_unit`

    def step(self, delta_camera, delta_focal, delta_landmark) -> "State":
        return State(
            se3_exp(delta_camera[:, :6]) @ self.w2c,
            self.landmarks + delta_landmark,
            self.log_focal + delta_focal,
            self.depth_scale + delta_camera[:, 6],
            self.depth_shift + delta_camera[:, 7],
        )


@dataclass
class Data:
    """Everything that stays fixed."""

    intrinsics: torch.Tensor  # [3,3] or [T,3,3]
    observations: torch.Tensor  # [T,N,2]
    mask: torch.Tensor  # [T,N]
    depths: torch.Tensor | None  # [T,N]
    depth_unit: torch.Tensor  # [T] typical depth per camera, makes the shift dimensionless
    pixel_sigma: float
    depth_sigma: float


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


def scale_focal(intrinsics: torch.Tensor, log_focal: torch.Tensor) -> torch.Tensor:
    factor = torch.ones_like(intrinsics)
    factor[..., 0, 0] = factor[..., 1, 1] = log_focal.exp()
    return intrinsics * factor


def compute_residuals(state: State, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera points [T,N,3] and residuals [T,N,3]; 0 where there is no observation."""
    points = to_camera(state.w2c, state.landmarks)
    pixels = project(points, scale_focal(data.intrinsics, state.log_focal))
    pixel = (pixels - data.observations) / data.pixel_sigma
    if data.depths is None:
        depth = torch.zeros_like(points[..., 2])
    else:
        shift = state.depth_shift * data.depth_unit
        target = state.depth_scale[:, None] * data.depths + shift[:, None]
        depth = (points[..., 2] - target) / (data.depth_sigma * data.depths)
    residuals = torch.cat([pixel, depth[..., None]], dim=-1)
    return points, torch.where(data.mask[..., None], residuals, 0.0)


def compute_jacobians(points: torch.Tensor, state: State, data: Data):
    """d residual / d camera [T,N,3,8], / d log_focal [T,N,3,1], / d landmark [T,N,3,3]."""
    K = scale_focal(data.intrinsics, state.log_focal)
    x, y, z = points.unbind(-1)
    fx, fy = K[..., 0, 0, None], K[..., 1, 1, None]  # [1] or [T,1]
    zero = torch.zeros_like(z)
    if data.depths is None:
        dz = d_scale = d_shift = zero
    else:
        dz = 1 / (data.depth_sigma * data.depths)
        d_scale = -data.depths * dz
        d_shift = -data.depth_unit[:, None] * dz
    d_point = torch.stack(
        [
            torch.stack([fx / z, zero, -fx * x / z**2], dim=-1) / data.pixel_sigma,
            torch.stack([zero, fy / z, -fy * y / z**2], dim=-1) / data.pixel_sigma,
            torch.stack([zero, zero, dz], dim=-1),
        ],
        dim=-2,
    )
    # exp(xi) P = P + translation + rotation x P  ->  dP/dxi = [I | -skew(P)]
    d_depth = torch.stack([zero, zero, zero, zero, d_scale, d_shift], dim=-1).unflatten(-1, (3, 2))
    j_camera = torch.cat([d_point, -d_point @ skew(points), d_depth], dim=-1)
    j_focal = torch.stack([fx * x / z, fy * y / z, zero], dim=-1)[..., None] / data.pixel_sigma
    j_landmark = d_point @ state.w2c[:, None, :3, :3]
    mask = data.mask[..., None, None]
    return tuple(torch.where(mask, j, 0.0) for j in (j_camera, j_focal, j_landmark))


@dataclass
class Prior:
    """Pulls the cameras (and focal length) towards their start. Residuals [T,8], and one for the focal.

    `camera_weight` and `focal_weight` count observations: moving a camera by one sigma costs as much as
    an error of one sigma in that many observations. Otherwise thousands of them would drown the prior.
    """

    start: torch.Tensor  # [T,4,4] world-to-camera
    sigma: torch.Tensor  # [8]: camera center (3), rotation in rad (3), depth scale, depth shift
    focal_sigma: float
    camera_weight: float
    focal_weight: float

    def residuals(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        def center(w2c):
            return -(w2c[:, :3, :3].mT @ w2c[:, :3, 3:])[..., 0]

        turn = state.w2c[:, :3, :3] @ self.start[:, :3, :3].mT
        skew_part = (turn - turn.mT) / 2
        rotation = torch.stack(
            [skew_part[:, 2, 1], skew_part[:, 0, 2], skew_part[:, 1, 0]], dim=-1
        )  # axis * sin(angle)
        moved = center(state.w2c) - center(self.start)
        depth = torch.stack([state.depth_scale - 1, state.depth_shift], dim=-1)
        return torch.cat([moved, rotation, depth], dim=-1) / self.sigma, state.log_focal / self.focal_sigma

    def jacobian(self, state: State) -> torch.Tensor:
        """d camera residual / d camera [T,8,8]."""
        turn = state.w2c[:, :3, :3] @ self.start[:, :3, :3].mT
        trace = turn.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
        eye = torch.eye(3, dtype=turn.dtype, device=turn.device)
        J = turn.new_zeros(len(turn), CAMERA_PARAMS, CAMERA_PARAMS)
        J[:, :3, :3] = -state.w2c[:, :3, :3].mT
        J[:, 3:6, 3:6] = (trace * eye - turn) / 2
        J[:, 6, 6] = J[:, 7, 7] = 1
        return J / self.sigma[:, None]

    def cost(self, state: State) -> torch.Tensor:
        camera, focal = self.residuals(state)
        return 0.5 * self.camera_weight * (camera**2).sum() + 0.5 * self.focal_weight * focal**2


def huber(residuals: torch.Tensor, delta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Total robust cost, and the weight [T,N,3] of every residual. Pixel and depth part separately."""
    norms = torch.stack([residuals[..., :2].norm(dim=-1), residuals[..., 2].abs()], dim=-1)
    cost = torch.where(norms <= delta, 0.5 * norms**2, delta * (norms - 0.5 * delta)).sum()
    weights = delta / norms.clamp_min(delta)
    return cost, weights[..., [0, 0, 1]]


def normal_equations(jacobians, residuals, weights, prior: Prior | None, state: State):
    """H = [[U, W], [W^T, V]] and gradient g. First block: all cameras, then the focal length (P = 8T + 1)."""
    j_camera, j_focal, j_landmark = jacobians
    T, N = residuals.shape[:2]
    P = CAMERA_PARAMS * T + 1
    w_camera, w_focal, w_landmark = (j * weights[..., None] for j in jacobians)

    blocks = torch.einsum("tnki,tnkj->tij", w_camera, j_camera)
    g_camera = torch.einsum("tnki,tnk->ti", w_camera, residuals)
    focal_focal = (w_focal * j_focal).sum()
    g_focal = (w_focal[..., 0] * residuals).sum()
    if prior is not None:
        r_camera, r_focal = prior.residuals(state)
        J = prior.jacobian(state)
        blocks = blocks + prior.camera_weight * J.mT @ J
        g_camera = g_camera + prior.camera_weight * (J.mT @ r_camera[..., None])[..., 0]
        focal_focal = focal_focal + prior.focal_weight / prior.focal_sigma**2
        g_focal = g_focal + prior.focal_weight * r_focal / prior.focal_sigma

    U = residuals.new_zeros(P, P)
    U[:-1, :-1] = torch.block_diag(*blocks)
    U[:-1, -1] = U[-1, :-1] = torch.einsum("tnki,tnk->ti", w_camera, j_focal[..., 0]).reshape(-1)
    U[-1, -1] = focal_focal
    V = torch.einsum("tnki,tnkj->nij", w_landmark, j_landmark)
    W = torch.cat(
        [
            torch.einsum("tnki,tnkj->tinj", w_camera, j_landmark).reshape(P - 1, N, 3),
            torch.einsum("tnk,tnkj->nj", w_focal[..., 0], j_landmark)[None],
        ]
    )
    g = torch.cat([g_camera.reshape(-1), g_focal[None]])
    return U, V, W, g, torch.einsum("tnki,tnk->ni", w_landmark, residuals)


def solve_schur(equations, damping: float, free: torch.Tensor):
    """One damped Gauss-Newton step (H + damping * diag H) delta = -g, for the `free` [P] camera unknowns.

    V (landmarks) is block diagonal, so the landmarks can be eliminated: first solve the small system
    S = U - W V^-1 W^T for the cameras, then get the landmarks from it.
    """
    U, V, W, g, g_landmark = equations
    U, W, g = U[free][:, free], W[free], g[free]

    def damp(H):  # the constant keeps blocks without any information invertible
        diagonal = H.diagonal(dim1=-2, dim2=-1)
        return H + torch.diag_embed(damping * diagonal + 1e-9)

    V_inv = torch.linalg.inv(damp(V))
    WV = torch.einsum("pni,nij->pnj", W, V_inv).flatten(1)
    S = damp(U) - WV @ W.flatten(1).T
    delta = torch.linalg.solve(S, WV @ g_landmark.reshape(-1) - g)
    rhs = g_landmark + torch.einsum("pni,p->ni", W, delta)
    delta_landmark = -(V_inv @ rhs[..., None])[..., 0]
    full = torch.zeros(len(free), dtype=U.dtype, device=U.device)
    full[free] = delta
    return full[:-1].reshape(-1, CAMERA_PARAMS), full[-1], delta_landmark


def bundle_adjustment(
    camera_poses: torch.Tensor,
    landmarks: torch.Tensor,
    observations: torch.Tensor,
    mask: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor | None = None,
    *,
    refine_focal: bool = False,
    refine_depth: bool = False,
    pose_prior: bool = False,
    pixel_sigma: float = 1.0,
    depth_sigma: float = 0.1,
    center_sigma: float = 0.02,
    rotation_sigma: float = 0.02,
    focal_sigma: float = 0.1,
    depth_scale_sigma: float = 0.1,
    huber_delta: float = 1.5,
    fixed_frame: int = 0,
    min_observations: int = 10,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    on_step: Callable[[BAResult], None] | None = None,
) -> BAResult:
    """
    Args:
        camera_poses: [T,4,4] camera-to-world
        landmarks:    [N,3] world
        observations: [T,N,2] pixel (u, v) of each landmark in each camera
        mask:         [T,N] which observations are valid
        intrinsics:   [3,3] or one per camera [T,3,3]
        depths:       [T,N] predicted depth of each landmark in each camera. Fixes the global scale and
                      landmarks with little parallax. None: reprojection only, the scale is then free.
        refine_focal: optimize one factor on all focal lengths (prior: focal_sigma, relative)
        refine_depth: optimize scale and shift of `depths` per camera (prior: depth_scale_sigma, relative)
        pose_prior:   keep cameras near their start (center_sigma: relative to the median scene depth,
                      rotation_sigma: rad)
        fixed_frame:  this camera does not move (otherwise the whole scene could)
        min_observations: cameras with fewer observations keep their pose
        on_step:      called with the start and with the result so far after every accepted step (for viewer/)
    """
    if refine_depth and depths is None:
        raise ValueError("refine_depth needs depths")
    dtype = landmarks.dtype
    camera_poses, landmarks, observations, intrinsics = (
        x.double() for x in (camera_poses, landmarks, observations, intrinsics)
    )
    T = len(camera_poses)
    w2c = torch.linalg.inv(camera_poses)
    if depths is not None:
        depths = depths.double()
        mask = mask & torch.isfinite(depths) & (depths > MIN_DEPTH)
        depths = torch.where(mask, depths, 1.0)
    z = to_camera(w2c, landmarks)[..., 2]
    mask = mask & (z > MIN_DEPTH)
    counts = mask.sum(dim=1)
    enough = counts >= min_observations

    free = torch.zeros(T, CAMERA_PARAMS, dtype=torch.bool, device=mask.device)
    free[:, :6] = enough[:, None]
    free[fixed_frame, :6] = False
    free[:, 6:] = refine_depth & enough[:, None]
    free = torch.cat([free.reshape(-1), free.new_tensor([refine_focal and bool(enough.any())])])

    z = depths if depths is not None else z
    scene_depth = z[mask].median() if mask.any() else z.new_tensor(1.0)
    depth_unit = torch.stack([z[t][mask[t]].median() if counts[t] else scene_depth for t in range(T)])
    data = Data(intrinsics, observations, mask, depths, depth_unit, pixel_sigma, depth_sigma)
    state = State(w2c, landmarks, w2c.new_zeros(()), w2c.new_ones(T), w2c.new_zeros(T))

    prior = None
    if pose_prior or refine_focal or refine_depth:
        inf = float("inf")
        center = center_sigma * float(scene_depth) if pose_prior else inf
        rotation = rotation_sigma if pose_prior else inf
        sigma = [center] * 3 + [rotation] * 3 + [depth_scale_sigma] * 2
        prior = Prior(w2c, w2c.new_tensor(sigma), focal_sigma, float(counts.max()), float(counts.sum()))

    def evaluate(state):
        points, residuals = compute_residuals(state, data)
        cost, weights = huber(residuals, huber_delta)
        if prior is not None:
            cost = cost + prior.cost(state)
        if (mask & (points[..., 2] <= MIN_DEPTH)).any():  # a landmark moved behind a camera
            cost = cost.new_tensor(float("inf"))
        return points, residuals, weights, cost

    moved = free[:-1].reshape(T, CAMERA_PARAMS)[:, 0]

    def as_result(converged: bool) -> BAResult:
        refined = camera_poses.clone()
        refined[moved] = torch.linalg.inv(state.w2c[moved])
        return BAResult(
            refined.to(dtype),
            state.landmarks.to(dtype),
            float(state.log_focal.exp()),
            state.depth_scale.to(dtype),
            (state.depth_shift * depth_unit).to(dtype),
            list(costs),
            converged,
        )

    points, residuals, weights, cost = evaluate(state)
    costs, converged = [float(cost)], False
    if on_step is not None:
        on_step(as_result(False))
    damping = 1e-3
    for _ in range(max_iterations if free.any() else 0):
        jacobians = compute_jacobians(points, state, data)
        equations = normal_equations(jacobians, residuals, weights, prior, state)
        accepted = False
        while not accepted and damping < 1e8:
            new_state = state.step(*solve_schur(equations, damping, free))
            candidate = evaluate(new_state)
            accepted = bool(candidate[-1] < cost)  # False for NaN
            damping = max(damping / 10, 1e-9) if accepted else damping * 10
        if not accepted:  # not even a tiny step helps: at a minimum
            converged = True
            break
        state = new_state
        points, residuals, weights, cost = candidate
        costs.append(float(cost))
        if on_step is not None:
            on_step(as_result(False))
        if costs[-2] - costs[-1] <= tolerance * costs[-2]:
            converged = True
            break

    return as_result(converged)
