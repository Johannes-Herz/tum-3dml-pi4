"""Smoke test for the environment. Run from the repo root on the GPU machine:

    uv run python scripts/check_env.py

Checks: CUDA + BF16, pi4 import + weights + forward (geometry and tracking),
the Pi3 evaluation harness imports, and our own package.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []


def check(name, fn):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001 - we want to report every failure
        results.append((name, False, f"{type(e).__name__}: {e}"))


def cuda():
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    assert torch.cuda.is_bf16_supported(), (
        "GPU has no BF16 support (need Ampere or newer)"
    )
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
    harness_root = ROOT / "third_party" / "Pi3"
    assert (harness_root / "videodepth" / "infer.py").exists(), (
        "third_party/Pi3 is not on the evaluation branch (run: git submodule update --init)"
    )
    assert (harness_root / "utils" / "models.py").exists(), (
        "pi4 adapter missing: switch third_party/Pi3 to branch pi4-evaluation"
    )
    sys.path.insert(0, str(harness_root))
    from pi3.models.pi3 import Pi3  # noqa: F401
    import hydra, rootutils, evo  # noqa: F401,E401

    return "pi3 model code + hydra, rootutils, evo import"


def own_package():
    import pi4_project  # noqa: F401

    return "pi4_project imports"


check("CUDA + BF16", cuda)
check("pi4 weights + forward", pi4_forward)
check("Pi3 evaluation harness", harness)
check("pi4_project package", own_package)

print()
for name, ok, info in results:
    print(f"[{'OK' if ok else 'FAIL'}] {name:<24} {info}")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
