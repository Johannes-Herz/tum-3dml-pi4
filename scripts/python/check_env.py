"""Smoke test for the environment. Run from the repo root on a GPU node:

    uv run python scripts/check_env.py

Checks: CUDA works (a real computation, not just "a GPU exists"), pi4 weights + forward
(geometry and tracking), the Pi3 evaluation harness, and our own package pi4x.
"""

import subprocess
import sys
from pathlib import Path


def find_root(start: Path) -> Path:
    """Repo root = first parent folder that has a pyproject.toml (works from scripts/ or any subfolder)."""
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    raise SystemExit(f"no pyproject.toml above {start}")


ROOT = find_root(Path(__file__).resolve().parent)
HARNESS = ROOT / "third_party" / "Pi3"
results = []


def check(name, fn):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001 - report every failure, keep going
        msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
        results.append((name, False, f"{type(e).__name__}: {msg}"))


def git(*args):
    out = subprocess.run(
        ["git", "-C", str(HARNESS), *args], capture_output=True, text=True
    )
    return out.stdout.strip() or out.stderr.strip()


def cuda():
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    assert torch.cuda.is_bf16_supported(), (
        "GPU has no BF16 support (need Ampere or newer)"
    )
    x = torch.ones(
        1024, 1024, device="cuda"
    )  # a real allocation + kernel, catches busy/broken GPUs
    assert float((x @ x)[0, 0]) == 1024.0
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    return (
        f"torch {torch.__version__}, CUDA {torch.version.cuda}, {name}, {mem:.0f} GiB"
    )


def pi4_forward():
    import torch
    from pi4 import Pi4

    model = Pi4.from_pretrained("yyfz233/Pi4").cuda().eval()
    images = torch.rand(
        1, 4, 3, 288, 512, device="cuda"
    )  # [B, T, 3, H, W], H/W divisible by 16

    geo = model(images)
    for key in ["local_points", "camera_poses", "metric_scale", "confidence"]:
        assert key in geo, f"missing output '{key}' (geometry only)"
    assert geo["local_points"].shape[:2] == (1, 4), geo["local_points"].shape

    trk = model(images, query_frame=0)
    for key in [
        "tracks_2d",
        "tracks_3d",
        "visibility",
        "tracking_confidence",
        "dynamic_mask",
    ]:
        assert key in trk, f"missing output '{key}' (with tracking)"

    peak = torch.cuda.max_memory_allocated() / 2**30
    return f"local_points {tuple(geo['local_points'].shape)}, tracks_2d {tuple(trk['tracks_2d'].shape)}, peak {peak:.1f} GiB"


def harness():
    if not HARNESS.exists() or not any(HARNESS.iterdir()):
        raise AssertionError(
            "third_party/Pi3 is empty -> run: git submodule update --init"
        )
    where = f"branch '{git('rev-parse', '--abbrev-ref', 'HEAD')}', commit {git('rev-parse', '--short', 'HEAD')}"
    if not (HARNESS / "videodepth" / "infer.py").exists():
        raise AssertionError(
            f"no evaluation code in third_party/Pi3 ({where}) -> "
            "git -C third_party/Pi3 switch pi4-evaluation"
        )
    if not (HARNESS / "utils" / "models.py").exists():
        raise AssertionError(
            f"evaluation code found but no pi4 adapter ({where}) -> "
            "switch to pi4-evaluation / apply pi4-eval-adapter.patch"
        )
    sys.path.insert(0, str(HARNESS))
    from pi3.models.pi3 import Pi3  # noqa: F401
    import hydra, rootutils, evo, open3d  # noqa: F401,E401

    return f"{where}; pi3 model code + hydra, rootutils, evo, open3d import"


def own_package():
    import pi4x

    return f"pi4x imports from {Path(pi4x.__file__).parent}"


check("CUDA computation", cuda)
check("pi4 weights + forward", pi4_forward)
check("Pi3 evaluation harness", harness)
check("pi4x package", own_package)

print()
for name, ok, info in results:
    print(f"[{'OK' if ok else 'FAIL'}] {name:<24} {info}")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
