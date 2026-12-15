"""Check that Sintel is laid out the way the Pi3/Pi4 evaluation code expects.

Needs only NumPy (no GPU, no PyTorch). Usage:
    python check_sintel.py data/sintel/training
"""

import sys
from pathlib import Path

import numpy as np

# The 14 sequences used for video depth and pose (configs/data/depth.yaml, relpose-distance.yaml)
SEQS = [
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
TAG = 202021.25  # magic number at the start of Sintel .dpt and .cam files


def read_dpt(path):
    with open(path, "rb") as f:
        tag = np.fromfile(f, np.float32, 1)[0]
        assert tag == TAG, f"bad .dpt tag in {path}"
        w, h = np.fromfile(f, np.int32, 1)[0], np.fromfile(f, np.int32, 1)[0]
        return np.fromfile(f, np.float32, w * h).reshape(h, w)


def read_cam(path):
    with open(path, "rb") as f:
        tag = np.fromfile(f, np.float32, 1)[0]
        assert tag == TAG, f"bad .cam tag in {path}"
        K = np.fromfile(f, np.float64, 9).reshape(3, 3)
        E = np.fromfile(f, np.float64, 12).reshape(3, 4)
        return K, E


def main(root):
    root = Path(root)
    ok = True
    total = 0
    for sub in ["final", "depth", "camdata_left"]:
        if not (root / sub).is_dir():
            print(f"MISSING folder: {root / sub}")
            ok = False
    if not ok:
        print(
            "\nExpected layout: <root>/final/<seq>/*.png, <root>/depth/<seq>/*.dpt, <root>/camdata_left/<seq>/*.cam"
        )
        return 1

    print(
        f"{'sequence':<12} {'images':>6} {'depth':>6} {'cams':>6}  depth range (m)   fx"
    )
    for seq in SEQS:
        imgs = sorted((root / "final" / seq).glob("*.png"))
        dpts = sorted((root / "depth" / seq).glob("*.dpt"))
        cams = sorted((root / "camdata_left" / seq).glob("*.cam"))
        line = f"{seq:<12} {len(imgs):>6} {len(dpts):>6} {len(cams):>6}"
        if not imgs or len(imgs) != len(dpts) or len(imgs) != len(cams):
            print(line + "  <-- MISMATCH or missing")
            ok = False
            continue
        d = read_dpt(dpts[0])
        K, E = read_cam(cams[0])
        print(line + f"  {d.min():6.2f}-{d.max():8.2f}  {K[0, 0]:7.1f}")
        total += len(imgs)

    print(f"\n{total} frames in {len(SEQS)} sequences.")
    print(
        "OK - layout matches the evaluation configs."
        if ok
        else "PROBLEMS found - see above."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/sintel/training"))
