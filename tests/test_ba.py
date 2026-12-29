"""Bundle adjustment on synthetic scenes with known answers. CPU only, no pi4 needed.

uv run --with pytest pytest tests          (Windows: .venv/Scripts/python tests/test_ba.py)
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from pi4x.ba import BAConfig, bundle_adjustment, refine
from pi4x.ba.metrics import abs_rel, ate, rotation_error
from pi4x.ba.problem import estimate_intrinsics
from pi4x.ba.solver import (
    Data,
    Prior,
    State,
    compute_jacobians,
    compute_residuals,
    project,
    se3_exp,
    to_camera,
)
from pi4x.models import BA_VARIANTS, CachedPi4, Pi4BA
from pi4x.datasets.sintel import static_correspondences

K = torch.tensor([[250.0, 0, 128], [0, 260.0, 64], [0, 0, 1]], dtype=torch.float64)
HEIGHT, WIDTH = 128, 256


def randn(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def cameras(frames):
    """Camera-to-world poses on a gentle arc."""
    s = torch.linspace(0, 1, frames, dtype=torch.float64)
    zero = torch.zeros_like(s)
    xi = torch.stack([1.0 * s, 0.2 * torch.sin(3 * s), 0.3 * s, zero, -0.1 * s, 0.03 * s], dim=-1)
    return se3_exp(xi)


def perturb(poses, translation=0.05, rotation=0.01, seed=1):
    xi = randn(len(poses), 6, seed=seed) * torch.tensor([translation] * 3 + [rotation] * 3)
    xi[0] = 0
    return poses @ se3_exp(xi.double())


def point_scene(frames=12, landmarks=300):
    rand = torch.rand(landmarks, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    world = (rand - 0.5) * torch.tensor([5.0, 2.5, 4.0]) + torch.tensor([0.5, 0, 6.0])
    poses = cameras(frames)
    points = to_camera(torch.linalg.inv(poses), world)
    pixels = project(points, K)
    mask = ((pixels >= 0) & (pixels <= torch.tensor([WIDTH - 1, HEIGHT - 1]))).all(-1)
    return poses, world, points, pixels, mask


def test_jacobians_match_autograd():
    poses, world, points, pixels, mask = point_scene(3, 5)
    w2c = torch.linalg.inv(poses)
    T, N = mask.shape
    zoom = K.repeat(T, 1, 1) * torch.tensor([1.0, 1.1, 1.3])[:, None, None]
    zoom[:, 2, 2] = 1
    unit = torch.tensor([5.0, 6.0, 7.0], dtype=torch.float64)
    data = Data(zoom, pixels, torch.ones_like(mask), points[..., 2] * 1.1, unit, 2.0, 0.1)
    state = State(
        w2c, world, torch.tensor(0.05, dtype=torch.float64),
        torch.tensor([1.0, 1.1, 0.9], dtype=torch.float64), 0.1 * randn(3, seed=8),
    )  # fmt: skip
    sigma = torch.tensor([0.1] * 3 + [0.02] * 3 + [0.1, 0.2], dtype=torch.float64)
    prior = Prior(torch.linalg.inv(perturb(poses, 0.1, 0.2)), sigma, 0.1, 7.0, 9.0)

    def residuals(camera, focal, landmarks):
        moved = state.step(camera, focal, landmarks)
        return compute_residuals(moved, data)[1], prior.residuals(moved)[0]

    zeros = (torch.zeros(T, 8).double(), torch.zeros(()).double(), torch.zeros(N, 3).double())
    auto, auto_prior = torch.autograd.functional.jacobian(residuals, zeros)
    j_camera, j_focal, j_landmark = compute_jacobians(compute_residuals(state, data)[0], state, data)
    j_prior = prior.jacobian(state)
    torch.testing.assert_close(auto[1], j_focal[..., 0])
    for t in range(T):
        torch.testing.assert_close(auto_prior[0][t, :, t], j_prior[t])
        for n in range(N):
            torch.testing.assert_close(auto[0][t, n, :, t], j_camera[t, n])
            torch.testing.assert_close(auto[2][t, n, :, n], j_landmark[t, n])


def test_refines_focal_length():
    poses, world, points, pixels, mask = point_scene()
    wrong = K.clone()
    wrong[0, 0] *= 0.9
    wrong[1, 1] *= 0.9
    args = (perturb(poses, 0.02, 0.005), world, pixels, mask, wrong, points[..., 2])
    fixed = bundle_adjustment(*args)
    refined = bundle_adjustment(*args, refine_focal=True, focal_sigma=10.0)
    assert fixed.focal_factor == 1
    assert abs(refined.focal_factor - 1 / 0.9) < 0.01, refined.focal_factor
    assert ate(refined.camera_poses.numpy(), poses.numpy()) < ate(fixed.camera_poses.numpy(), poses.numpy()) / 5


def test_refines_depth_per_frame():
    """Every frame's depth is off by its own scale and shift. They are recovered up to one global scale."""
    poses, world, points, pixels, mask = point_scene()
    scale = 1 + 0.1 * randn(len(poses), seed=9).clamp(-2, 2)
    shift = 0.3 * randn(len(poses), seed=10).clamp(-2, 2)
    z = points[..., 2]
    depths = (z - shift[:, None]) / scale[:, None]
    result = bundle_adjustment(
        perturb(poses), world, pixels, mask, K, depths, refine_depth=True, depth_scale_sigma=10.0
    )
    corrected = result.depth_scale[:, None] * depths + result.depth_shift[:, None]
    ratio = (corrected / z)[mask]
    assert (depths / z)[mask].std() > 0.05
    assert ratio.std() / ratio.mean() < 1e-3, ratio.std()


def test_pose_prior_holds_cameras():
    """With misleading tracks, a tight prior keeps the start and a loose one does not."""
    poses, world, points, pixels, mask = point_scene()
    drifting = pixels + torch.linspace(0, 6, len(poses), dtype=torch.float64)[:, None, None]
    args = (poses, world, drifting, mask, K, points[..., 2])

    def moved(**kwargs):
        return float((bundle_adjustment(*args, **kwargs).camera_poses - poses).abs().max())

    free, held = moved(), moved(pose_prior=True, center_sigma=1e-4, rotation_sigma=1e-4)
    loose = moved(pose_prior=True, center_sigma=100, rotation_sigma=100)
    assert held < free / 20, (free, held)
    assert abs(loose - free) < 0.05 * free, (free, loose)


def test_recovers_exact_scene_from_perturbed_start():
    poses, world, points, pixels, mask = point_scene()
    start = perturb(poses)
    result = bundle_adjustment(
        start, world + 0.1 * randn(*world.shape, seed=2), pixels, mask, K, points[..., 2]
    )
    assert result.converged
    assert (start - poses).abs().max() > 0.05
    torch.testing.assert_close(result.camera_poses, poses, atol=1e-5, rtol=0)
    seen = mask.sum(0) >= 2
    torch.testing.assert_close(result.landmarks[seen], world[seen], atol=1e-4, rtol=0)


def test_works_without_depth():
    """Reprojection only: correct up to the global scale."""
    poses, world, _, pixels, mask = point_scene()
    start = perturb(poses)
    result = bundle_adjustment(start, world + 0.05 * randn(*world.shape, seed=2), pixels, mask, K)
    assert ate(start.numpy(), poses.numpy()) > 0.02
    assert ate(result.camera_poses.numpy(), poses.numpy()) < 1e-4


def test_noise_and_outliers():
    poses, world, points, pixels, mask = point_scene()
    noisy = pixels + 0.5 * randn(*pixels.shape, seed=3)
    outlier = torch.rand(mask.shape, generator=torch.Generator().manual_seed(4)) < 0.05
    noisy[outlier] += 40 * randn(*pixels.shape, seed=5)[outlier]
    depths = points[..., 2] * (1 + 0.05 * randn(*mask.shape, seed=6))
    start = perturb(poses)
    result = bundle_adjustment(
        start, world + 0.1 * randn(*world.shape, seed=2), noisy, mask, K, depths
    )
    before, after = (ate(p.numpy(), poses.numpy()) for p in (start, result.camera_poses))
    assert after < before / 4, (before, after)
    assert all(b < a for a, b in zip(result.costs, result.costs[1:]))


def test_camera_without_observations_keeps_its_pose():
    poses, world, points, pixels, mask = point_scene()
    start = perturb(poses)
    mask[5] = False
    result = bundle_adjustment(start, world, pixels, mask, K, points[..., 2])
    torch.testing.assert_close(result.camera_poses[5], start[5], rtol=0, atol=0)
    assert torch.isfinite(result.camera_poses).all()


def plane_scene(frames=8):
    """Dense depth maps [T,H,W] of a tilted plane, seen from `cameras`."""
    poses = cameras(frames)
    normal, offset = torch.tensor([0.3, 0.2, 1.0], dtype=torch.float64), 6.0
    v, u = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
    pixels = torch.stack([u, v, torch.ones_like(u)], dim=-1).double()
    rays = pixels @ torch.linalg.inv(K).T
    world_rays = torch.einsum("tij,hwj->thwi", poses[:, :3, :3], rays)
    z = (offset - poses[:, :3, 3] @ normal)[:, None, None] / (world_rays @ normal)
    return poses, z, rays[None] * z[..., None], pixels[..., :2]


def fake_prediction(query, poses, start, z, local):
    """What pi4 would return for the plane: perfect depth and tracks, poses `start`."""
    frames = len(poses)
    world = local[query].reshape(-1, 3) @ poses[query, :3, :3].T + poses[query, :3, 3]
    tracks = project(to_camera(torch.linalg.inv(poses), world), K).reshape(frames, HEIGHT, WIDTH, 2)
    ones = torch.ones(1, frames, HEIGHT, WIDTH)
    dynamic = 0 * ones
    dynamic[..., :40] = 1  # a "moving object" on the left, with wrong tracks
    tracks[:, :, :40] += 15
    return dict(
        local_points=local[None].float(), camera_poses=start[None].float(), confidence=ones,
        metric_scale=torch.ones(1), tracks_2d=tracks[None].float(), visibility=ones,
        tracking_confidence=ones, dynamic_mask=dynamic, query_frame=torch.tensor([query]),
    )  # fmt: skip


def test_refine_on_pi4_like_output():
    poses, z, local, _ = plane_scene()
    start = perturb(poses)
    predictions = [fake_prediction(q, poses, start, z, local) for q in (0, 7)]
    torch.testing.assert_close(
        estimate_intrinsics(predictions[0]["local_points"][0], predictions[0]["confidence"][0]),
        K.expand(8, 3, 3), atol=1e-2, rtol=0,
    )  # fmt: skip
    refined, problem, result = refine(predictions)
    assert result is not None and (problem.observations[0, : 1000, 0] >= 0).all()
    before = ate(start.numpy(), poses.numpy())
    after = ate(refined["camera_poses"][0].numpy(), poses.numpy())
    assert after < before / 20, (before, after)
    assert refined["camera_poses"].shape == (1, 8, 4, 4)
    assert refined["camera_poses"].dtype == torch.float32


def test_zoom():
    """Every camera has its own focal length; the shared fit would be wrong."""
    poses, world, points, _, mask = point_scene()
    zoom = K.repeat(len(poses), 1, 1)
    zoom[:, [0, 1], [0, 1]] *= torch.linspace(1, 2, len(poses), dtype=torch.float64)[:, None]
    result = bundle_adjustment(
        perturb(poses), world, project(points, zoom), mask, zoom, points[..., 2]
    )
    torch.testing.assert_close(result.camera_poses, poses, atol=1e-5, rtol=0)

    v, u = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
    pixels = torch.stack([u, v, torch.ones_like(u)], dim=-1).double()
    local = 5 * torch.einsum("tij,hwj->thwi", torch.linalg.inv(zoom), pixels)
    fitted = estimate_intrinsics(local, torch.ones(local.shape[:3]))
    torch.testing.assert_close(fitted, zoom, atol=1e-3, rtol=0)


def test_refine_keeps_poses_if_everything_moves():
    poses, z, local, _ = plane_scene()
    prediction = fake_prediction(0, poses, perturb(poses), z, local)
    prediction["dynamic_mask"][:] = 1
    refined, _, result = refine([prediction], BAConfig())
    assert result is None
    assert torch.equal(refined["camera_poses"], prediction["camera_poses"])


class FakePi4(torch.nn.Module):
    """Returns the plane scene; its depth maps are off by a different factor in every frame."""

    def __init__(self):
        super().__init__()
        self.poses, z, local, _ = plane_scene()
        self.z, self.local = z, local
        self.start = perturb(self.poses)
        self.factor = torch.linspace(0.9, 1.1, len(z), dtype=torch.float64)[:, None, None, None]
        self.queries = []

    def forward(self, images, query_frame=None):
        self.queries.append(query_frame)
        out = fake_prediction(query_frame or 0, self.poses, self.start, self.z, self.local)
        return {**out, "local_points": (self.local * self.factor)[None].float()}


def test_variants_and_cache():
    fake, images = FakePi4(), torch.rand(1, 8, 3, HEIGHT, WIDTH)
    gt_depth = fake.z.numpy()
    with tempfile.TemporaryDirectory() as folder:
        out = {}
        for name, config in BA_VARIANTS.items():
            # a new object each time, as in separate runs of the harness
            model = Pi4BA(CachedPi4(lambda: fake, "fake", cache_dir=Path(folder)), config)
            out[name] = model(images)
            assert set(out[name]) == {"local_points", "camera_poses", "metric_scale", "confidence"}
            assert all(torch.isfinite(x).all() for x in out[name].values())
        assert fake.queries == [0, 4, 7]  # pi4 ran for the first variant only
        assert len(list(Path(folder).iterdir())) == 1

        uncached = Pi4BA(CachedPi4(lambda: fake, "fake", cache_dir=None), BA_VARIANTS["pi4x-ba"])(images)
        for key, value in uncached.items():
            assert torch.equal(value, out["pi4x-ba"][key]), key

        model(images.flip(1))  # other images: not taken from the cache
        assert len(fake.queries) == 9
        model(images[:, :1])  # a single image: plain pi4
        assert fake.queries[9:] == [None]

    def depth_error(name):
        return abs_rel(out[name]["local_points"][0, ..., 2].numpy(), gt_depth)

    original = abs_rel((fake.local * fake.factor)[..., 2].numpy(), gt_depth)
    assert depth_error("pi4x-ba") == depth_error("pi4x-ba-prior")
    assert math.isclose(depth_error("pi4x-ba"), original, rel_tol=1e-4)
    assert depth_error("pi4x-ba-prior-depth") < original / 2


def test_ate_needs_a_moving_camera():
    poses = cameras(12).numpy()
    still = poses.copy()
    still[:, :3, 3] = 1.0
    assert math.isnan(ate(poses, still))
    assert ate(still, poses) > 0


def test_rotation_error():
    poses = cameras(12).numpy()
    whole_scene_turned = se3_exp(randn(6, seed=11)).numpy() @ poses
    assert rotation_error(whole_scene_turned, poses) < 1e-6
    jump = poses.copy()  # one camera turned by 6 degrees: wrong in 2 of the 11 steps
    turn = torch.tensor([0, 0, 0, 0, math.radians(6), 0], dtype=torch.float64)
    jump[5] = jump[5] @ se3_exp(turn).numpy()
    assert math.isclose(rotation_error(jump, poses), 6 * math.sqrt(2 / 11), rel_tol=1e-6)


def test_sintel_correspondences():
    poses, z, local, pixels = plane_scene()
    expected = fake_prediction(2, poses, poses, z, local)["tracks_2d"][0].double()
    query = pixels[::16, 48::16].reshape(-1, 2)
    xy, visible = static_correspondences(
        np.repeat(K[None].numpy(), 8, 0), torch.linalg.inv(poses).numpy(), z.numpy(), 2, query.numpy()
    )
    expected = expected[:, query[:, 1].long(), query[:, 0].long()].numpy()
    assert visible[2].all() and visible.mean() > 0.5
    np.testing.assert_allclose(xy[visible], expected[visible], atol=1e-3)
    z[4] *= 0.5  # something in front of the plane: everything is occluded in frame 4
    _, visible = static_correspondences(
        np.repeat(K[None].numpy(), 8, 0), torch.linalg.inv(poses).numpy(), z.numpy(), 2, query.numpy()
    )
    assert not visible[4].any() and math.isclose(visible[2].mean(), 1)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
