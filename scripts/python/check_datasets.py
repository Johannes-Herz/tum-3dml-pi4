"""Check the downloaded evaluation datasets (Sintel, NRGBD, SegTrackv2, Track4World).

    uv run python scripts/python/check_datasets.py                    # all
    uv run python scripts/python/check_datasets.py sintel nrgbd       # some
    uv run --no-project --with numpy python scripts/python/check_datasets.py sintel   # on Windows

The Sintel and tracking checks need NumPy; the others use the standard library.
Sintel and NRGBD are checked against exactly what the Pi3 harness loaders need.
"""

import sys
from pathlib import Path


def find_root(start: Path) -> Path:
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    raise SystemExit(f"no pyproject.toml above {start}")


DATA = find_root(Path(__file__).resolve().parent) / "data"

# the 14 Sintel sequences used for depth and pose (configs/data/depth.yaml, relpose-distance.yaml)
SINTEL_SEQS = [
    "alley_2",
    "ambush_4",
    "ambush_5",
    "ambush_6",
    "cave_2",
    "cave_4",
    "market_2",
    "market_5",
    "market_6",
    "shaman_3",
    "sleeping_1",
    "sleeping_2",
    "temple_2",
    "temple_3",
]
SINTEL_TAG = 202021.25  # magic number at the start of Sintel .dpt and .cam files

# scenes in the harness' NRGBD-dense list (datasets/seq-id-maps/NRGBD_mv-recon_seq-id-map-kf100.json)
NRGBD_SCENES = [
    "breakfast_room",
    "complete_kitchen",
    "green_room",
    "grey_white_room",
    "kitchen",
    "morning_apartment",
    "staircase",
    "thin_geometry",
    "whiteroom",
]


def size(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return f"{total / 2**30:.2f} GB" if total > 2**30 else f"{total / 2**20:.0f} MB"


def check_sintel() -> bool:
    import numpy as np

    def read_dpt(path):
        with open(path, "rb") as f:
            assert np.fromfile(f, np.float32, 1)[0] == SINTEL_TAG, (
                f"bad .dpt tag in {path}"
            )
            w, h = np.fromfile(f, np.int32, 1)[0], np.fromfile(f, np.int32, 1)[0]
            return np.fromfile(f, np.float32, w * h).reshape(h, w)

    def read_cam(path):
        with open(path, "rb") as f:
            assert np.fromfile(f, np.float32, 1)[0] == SINTEL_TAG, (
                f"bad .cam tag in {path}"
            )
            return np.fromfile(f, np.float64, 9).reshape(
                3, 3
            )  # K (followed by the 3x4 extrinsics)

    root = DATA / "sintel" / "training"
    print(f"\n=== Sintel ({root})")
    missing = [
        sub for sub in ["final", "depth", "camdata_left"] if not (root / sub).is_dir()
    ]
    if missing:
        print(
            f"MISSING folders {missing} - run: bash scripts/bash/download_eval_data.sh sintel"
        )
        return False
    ok, total = True, 0
    print(
        f"{'sequence':<12} {'images':>6} {'depth':>6} {'cams':>6}  depth range (m)   fx"
    )
    for seq in SINTEL_SEQS:
        imgs = sorted((root / "final" / seq).glob("*.png"))
        dpts = sorted((root / "depth" / seq).glob("*.dpt"))
        cams = sorted((root / "camdata_left" / seq).glob("*.cam"))
        line = f"{seq:<12} {len(imgs):>6} {len(dpts):>6} {len(cams):>6}"
        if not imgs or len(imgs) != len(dpts) or len(imgs) != len(cams):
            print(line + "  <-- MISMATCH or missing")
            ok = False
            continue
        d, K = read_dpt(dpts[0]), read_cam(cams[0])
        print(line + f"  {d.min():6.2f}-{d.max():8.2f}  {K[0, 0]:7.1f}")
        total += len(imgs)
    print(
        f"{total} frames in {len(SINTEL_SEQS)} sequences (expected 643). Sky depth ~1e11 is normal."
    )
    return ok


def check_nrgbd() -> bool:
    root = DATA / "nrgbd"
    print(f"\n=== NRGBD ({root})")
    if not root.is_dir():
        print("MISSING - run: bash scripts/bash/download_eval_data.sh nrgbd")
        return False
    ok = True
    folders = sorted(d.name for d in root.iterdir() if d.is_dir())
    extra = [d for d in folders if d not in NRGBD_SCENES]
    if extra:  # the loader treats every folder as a scene and would fail on these
        print(
            f"EXTRA folders (the eval loader would try to load them as scenes, remove/move them): {extra}"
        )
        ok = False
    print(f"{'scene':<20} {'images':>6} {'depth':>6} {'poses':>6}")
    for scene in NRGBD_SCENES:
        s = root / scene
        if not s.is_dir():
            print(f"{scene:<20}  MISSING")
            ok = False
            continue
        imgs = (
            sorted((s / "images").glob("img*.png")) if (s / "images").is_dir() else []
        )
        deps = (
            sorted((s / "depth").glob("depth*.png")) if (s / "depth").is_dir() else []
        )
        lines = (
            [l for l in (s / "poses.txt").read_text().splitlines() if l.strip()]
            if (s / "poses.txt").exists()
            else []
        )
        n_poses = len(lines) // 4  # one 4x4 matrix per frame
        good = (
            len(imgs) == len(deps) == n_poses > 0
            and (s / "images" / "img0.png").exists()
        )
        ok &= good
        print(
            f"{scene:<20} {len(imgs):>6} {len(deps):>6} {n_poses:>6}  {'' if good else '<-- PROBLEM'}"
        )
    print(f"size: {size(root)}")
    return ok


def check_segtrackv2() -> bool:
    root = DATA / "segtrackv2"
    print(f"\n=== SegTrackv2 ({root})")
    if not root.is_dir():
        print("MISSING - run: bash scripts/bash/download_eval_data.sh segtrackv2")
        return False
    imgs_dir = next(root.rglob("JPEGImages"), None)
    gt_dir = next(root.rglob("GroundTruth"), None)
    if imgs_dir is None or gt_dir is None:
        print(
            f"expected JPEGImages/ and GroundTruth/ somewhere below; found: {[p.name for p in root.iterdir()]}"
        )
        return False
    print(f"images: {imgs_dir.relative_to(DATA)}   masks: {gt_dir.relative_to(DATA)}")
    print(f"{'sequence':<20} {'frames':>6} {'objects':>7} {'masks':>6}")
    ok = True
    for seq in sorted(d for d in imgs_dir.iterdir() if d.is_dir()):
        frames = [
            f for f in seq.iterdir() if f.suffix.lower() in (".png", ".jpg", ".bmp")
        ]
        gt = gt_dir / seq.name
        sub = sorted(d for d in gt.iterdir() if d.is_dir()) if gt.is_dir() else []
        objects = (
            len(sub) if sub else 1
        )  # multi-object sequences have one subfolder per object
        masks = (
            sum(1 for d in (sub or [gt]) for f in d.iterdir() if f.is_file())
            if gt.is_dir()
            else 0
        )
        good = gt.is_dir() and masks > 0
        ok &= good
        print(
            f"{seq.name:<20} {len(frames):>6} {objects:>7} {masks:>6}  {'' if good else '<-- no masks'}"
        )
    print(f"size: {size(root)}")
    return ok


def check_tracking() -> bool:
    import numpy as np

    root = DATA / "track4world" / "evaluation" / "track"
    print(f"\n=== Track4World tracking subsets ({root})")
    if not any(root.glob("pstudio_mini/*.npz")):
        print("MISSING - run: bash scripts/bash/download_eval_data.sh tracking_mini")
        return False
    ok = True
    print(f"{'set':<14} {'clips':>6} {'frames':>8} {'points':>10} {'size':>8}")
    for name in ["pstudio_mini", "adt_mini", "po_mini"]:  # only PStudio is required
        files = sorted((root / name).glob("*.npz"))
        if not files:
            print(f"{name:<14} not downloaded (optional)")
            continue
        shapes = []
        for f in files:
            try:
                with np.load(f) as d:
                    shape, tracks = d["visibility"].shape, d["tracks_XYZ"].shape
                    if tracks != (*shape, 3) or len(d["images_jpeg_bytes"]) != shape[0]:
                        raise ValueError(f"shapes do not match: {shape}, {tracks}")
                    if shape[0] < 50:
                        raise ValueError(f"only {shape[0]} frames, the eval needs 50")
                    shapes.append(shape)
            except Exception as e:
                print(f"{f.name}  <-- PROBLEM: {e}")
                ok = False
        if shapes:
            t, n = zip(*shapes)
            print(
                f"{name:<14} {len(files):>3}/50 {min(t):>4}-{max(t)} {min(n):>5}-{max(n)} {size(root / name):>8}"
            )
    return ok


CHECKS = {
    "sintel": check_sintel,
    "nrgbd": check_nrgbd,
    "segtrackv2": check_segtrackv2,
    "tracking": check_tracking,
}
wanted = sys.argv[1:] or list(CHECKS)
unknown = [w for w in wanted if w not in CHECKS]
if unknown:
    raise SystemExit(f"unknown dataset(s) {unknown}; choose from {list(CHECKS)}")
results = {name: CHECKS[name]() for name in wanted}
print()
for name, ok in results.items():
    print(f"[{'OK' if ok else 'CHECK'}] {name}")
sys.exit(0 if all(results.values()) else 1)
