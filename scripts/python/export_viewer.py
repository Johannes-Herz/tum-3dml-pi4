"""Prepare Sintel sequences for the viewer: pi4 and every bundle-adjustment variant. CPU only, no pi4 needed.

    python scripts/python/export_viewer.py                               # everything that is available
    python scripts/python/export_viewer.py --sequences cave_4 sleeping_2
    python viewer/serve.py                                               # then look at it

Uses outputs/cache/pi4 if the sequence is in there, otherwise outputs/pi4x-ba/inspect together with the depth
maps in outputs/pi4/videodepth. Writes outputs/viewer/sintel/<sequence>/.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi4x.ba import BAConfig
from pi4x.datasets.sintel import DEV_SEQUENCES, SEQUENCES
from pi4x.export.ba import ba_run, load_cached, load_saved, shared_arrays
from pi4x.export.scene import export_sequence
from pi4x.models import BA_VARIANTS, CachedPi4


class NotCached(Exception):
    pass


def no_pi4():
    raise NotCached


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES + DEV_SEQUENCES, metavar="SEQ")
    parser.add_argument("--variants", nargs="+", choices=list(BA_VARIANTS), default=list(BA_VARIANTS))
    parser.add_argument("--points", type=int, default=30_000, help="points per frame (default: %(default)s)")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sintel" / "training")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    cache = CachedPi4(no_pi4, "yyfz233/Pi4", cache_dir=args.outputs / "cache" / "pi4")
    missing = []
    for name in args.sequences or SEQUENCES + DEV_SEQUENCES:
        start = time.time()
        try:
            # all variants choose their landmarks the same way, so they share one problem
            sequence, problem = load_cached(name, args.data, cache, BAConfig())
        except NotCached:
            if not (args.outputs / "pi4x-ba" / "inspect" / f"{name}.npz").is_file():
                missing.append(name)
                continue
            sequence, problem = load_saved(name, args.data, args.outputs)
        runs = [ba_run(variant, BA_VARIANTS[variant], sequence, problem) for variant in args.variants]
        folder = args.outputs / "viewer" / "sintel" / name
        scene = export_sequence(folder, sequence, runs, "sintel", {"ba": shared_arrays(problem)}, args.points)
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6
        scores = "  ".join(
            f"{r['name'].removeprefix('pi4x-')} {'skipped' if r['skipped'] else 'n/a' if r['ate'][-1] is None else format(r['ate'][-1], '.4f')}"
            for r in scene["runs"]
        )
        print(f"{name}: {time.time() - start:.0f} s, {size:.0f} MB | ATE {scores}", flush=True)
    if missing:
        print(f"not available on this computer: {' '.join(missing)}")
        if args.sequences:
            sys.exit(1)


if __name__ == "__main__":
    main()
