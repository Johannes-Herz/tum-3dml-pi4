"""Bundle adjustment on synthetic scenes with known answers. CPU only, no pi4 needed.

uv run --with pytest pytest tests          (Windows: .venv/Scripts/python tests/test_ba.py)
"""

import math

import numpy as np
import torch

from pi4x.ba import BAConfig, bundle_adjustment, refine
from pi4x.ba.metrics import ate
from pi4x.ba.problem import estimate_intrinsics
from pi4x.ba.solver import compute_jacobians, compute_residuals, project, se3_exp, to_camera
from pi4x.models import Pi4BA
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
    mask = torch.ones_like(mask)
    w2c = torch.linalg.inv(poses)
    depths = points[..., 2] * 1.1

    def residuals(xi, landmarks):
        moved = to_camera(se3_exp(xi) @ w2c, landmarks)
        return compute_residuals(moved, K, pixels, mask, depths, 2.0, 0.1)

    auto_pose, auto_landmark = torch.autograd.functional.jacobian(
        residuals, (torch.zeros(3, 6, dtype=torch.float64), world)
    )
    j_pose, j_landmark = compute_jacobians(points, w2c[:, :3, :3], K, mask, depths, 2.0, 0.1)
    for t in range(3):
        for n in range(5):
            torch.testing.assert_close(auto_pose[t, n, :, t], j_pose[t, n])
            torch.testing.assert_close(auto_landmark[t, n, :, n], j_landmark[t, n])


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


def test_pi4x_ba_model():
    poses, z, local, _ = plane_scene()
    start = perturb(poses)
    queries = []

    class FakePi4(torch.nn.Module):
        def forward(self, images, query_frame=None):
            queries.append(query_frame)
            return fake_prediction(query_frame or 0, poses, start, z, local)

    model = Pi4BA(FakePi4())
    out = model(torch.zeros(1, 8, 3, HEIGHT, WIDTH))
    assert queries == [0, 4, 7]
    assert set(out) == {"local_points", "camera_poses", "metric_scale", "confidence"}
    assert ate(out["camera_poses"][0].numpy(), poses.numpy()) < ate(start.numpy(), poses.numpy()) / 20
    model(torch.zeros(1, 1, 3, HEIGHT, WIDTH))  # a single image: plain pi4
    assert queries[3:] == [None]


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
