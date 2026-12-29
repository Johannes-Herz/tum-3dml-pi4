"""Viewer export. CPU only, no pi4 needed.

uv run --with pytest pytest tests          (Windows: .venv/Scripts/python tests/test_export.py)
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from test_ba import K, cameras, fake_prediction, perturb, plane_scene, point_scene, randn

from pi4x.ba import BAConfig, bundle_adjustment, refine
from pi4x.ba.metrics import center_errors
from pi4x.ba.problem import estimate_intrinsics
from pi4x.export.ba import ba_run, shared_arrays
from pi4x.export.scene import Run, Sequence, align_poses, depth_edges, export_sequence
from pi4x.models import BA_VARIANTS


def read(folder, description):
    raw = (folder / description["file"]).read_bytes()
    assert len(raw) == description["bytes"]
    return {
        name: np.frombuffer(raw, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"])
        for name, a in description["arrays"].items()
    }


def test_on_step_changes_nothing():
    poses, world, points, pixels, mask = point_scene()
    args = (perturb(poses), world + 0.05 * randn(*world.shape, seed=2), pixels, mask, K, points[..., 2])
    options = dict(refine_focal=True, refine_depth=True, pose_prior=True)
    steps = []
    plain, watched = bundle_adjustment(*args, **options), bundle_adjustment(*args, **options, on_step=steps.append)
    assert plain.costs == watched.costs and len(steps) == len(plain.costs) > 2
    torch.testing.assert_close(steps[0].camera_poses, args[0], atol=1e-12, rtol=0)
    assert torch.equal(steps[0].landmarks, args[1])
    assert [len(s.costs) for s in steps] == list(range(1, len(steps) + 1))
    for other in (watched, steps[-1]):
        for key in ("camera_poses", "landmarks", "depth_scale", "depth_shift"):
            assert torch.equal(getattr(plain, key), getattr(other, key)), key
        assert plain.focal_factor == other.focal_factor


def test_align_poses():
    poses = cameras(10).numpy()
    turn = cameras(3)[2].numpy()
    moved = turn @ poses
    moved[:, :3, 3] *= 2.5
    np.testing.assert_allclose(align_poses(moved, poses), poses, atol=1e-9)
    still = poses.copy()
    still[:, :3, 3] = 1.0  # a camera that only turns: use its orientation
    np.testing.assert_allclose(align_poses(turn @ still, still), still, atol=1e-9)


def test_depth_edges():
    z = np.ones((1, 6, 8))
    z[:, :, 4:] = 2
    edges = depth_edges(z)
    assert edges[0, :, 3:5].all() and edges.sum() == 12


def test_export_matches_refine():
    poses, z, local, _ = plane_scene()
    start = perturb(poses)
    predictions = [fake_prediction(q, poses, start, z, local) for q in (0, 7)]
    config = BA_VARIANTS["pi4x-ba-prior-focal-depth"]
    refined, problem, result = refine(predictions, config)
    T, H, W = z.shape
    first = predictions[0]
    sequence = Sequence(
        "plane", np.full((T, H, W, 3), 90, np.uint8), first["local_points"][0].numpy(), first["camera_poses"][0].numpy(),
        poses.numpy(), estimate_intrinsics(first["local_points"][0], first["confidence"][0]).numpy(),
        first["confidence"][0].numpy(), first["dynamic_mask"][0].numpy(),
    )  # fmt: skip
    run = ba_run("full", config, sequence, problem)
    skipped = ba_run("none", BAConfig(min_landmarks=10**6), sequence, problem)
    assert skipped.skipped and not run.skipped
    other = Run("other", poses.numpy()[None])  # a modification that only has new poses
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        export_sequence(folder, sequence, [run, skipped, other], "test", {"ba": shared_arrays(problem)}, 500)
        scene = json.loads((folder / "scene.json").read_text())
        points = read(folder, scene["points"])
        assert scene["points"]["counts"] == [500] * T and points["position"].shape == (500 * T, 3)
        assert set(points["moving"]) == {0, 1}
        pi4, ba, none, last = scene["runs"]
        data, extra = read(folder, ba["data"]), ba["extras"]["ba"]
        assert ba["steps"] == len(result.costs) == len(extra["costs"]) == len(ba["ate"])
        np.testing.assert_allclose(data["poses"][0], start.numpy(), atol=1e-6)
        np.testing.assert_allclose(data["poses"][-1], refined["camera_poses"][0].numpy(), atol=1e-6)
        np.testing.assert_allclose(data["center_errors"][-1], center_errors(refined["camera_poses"][0].numpy(), poses.numpy()), atol=1e-6)
        distance = np.linalg.norm(data["gt"][0][:, :3, 3] - data["poses"][0][:, :3, 3], axis=1)
        assert np.sqrt((distance**2).mean()) < np.linalg.norm(start[:, :3, 3] - poses[:, :3, 3], axis=1).max()
        np.testing.assert_allclose(read(folder, extra["arrays"])["landmarks"][-1], result.landmarks.numpy(), atol=1e-6)
        # depth and focal correction, as the viewer applies it
        scale, shift, focal = data["correction"][-1].T[:, :, None, None]
        old = first["local_points"][0].numpy()
        new_z = np.maximum(scale * old[..., 2] + shift, 0.1 * old[..., 2])
        np.testing.assert_allclose(old[..., 0] / old[..., 2] / focal * new_z, refined["local_points"][0, ..., 0].numpy(), atol=1e-4)
        assert none["steps"] == 1 and none["ate"] == pi4["ate"] and last["ate"][0] < 1e-6 and last["extras"] == {}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
