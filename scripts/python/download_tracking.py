"""Download tracking clips from Track4World's evaluation zip, without fetching the whole 31.5 GB file.

    uv run --no-project --with remotezip --with numpy --with pillow \\
        python scripts/python/download_tracking.py --clips mini     # 6 PStudio clips, ~30 MB
        python scripts/python/download_tracking.py                  # all 50 PStudio clips, 266 MB

Also works on Windows. ADT and PointOdyssey (--datasets adt po) are ~1.5 GB each. Existing clips are kept.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from remotezip import RemoteZip

from pi4x.tracking.data import FOLDERS, MINI_CLIPS, dataset_dir

URL = "https://huggingface.co/TencentARC/Track4World/resolve/main/evaluation_datasets.zip"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--datasets", nargs="+", choices=list(FOLDERS), default=["pstudio"])
parser.add_argument("--clips", choices=["mini", "all"], default="all")
args = parser.parse_args()

with RemoteZip(URL) as archive:
    for dataset in args.datasets:
        if args.clips == "mini" and dataset not in MINI_CLIPS:
            raise SystemExit(f"no mini subset defined for {dataset}")
        folder = dataset_dir(ROOT / "data", dataset)
        folder.mkdir(parents=True, exist_ok=True)
        members = [
            m
            for m in archive.infolist()
            if m.filename.startswith(f"evaluation/track/{FOLDERS[dataset]}/")
            and m.filename.endswith(".npz")
            and (args.clips == "all" or Path(m.filename).stem in MINI_CLIPS[dataset])
        ]
        todo = []
        for member in members:
            target = folder / Path(member.filename).name
            if not (target.is_file() and target.stat().st_size == member.file_size):
                todo.append((member, target))
        megabytes = sum(m.compress_size for m, _ in todo) / 1e6
        print(f"{dataset}: {len(members)} clips, {len(todo)} to download ({megabytes:.0f} MB)")
        for i, (member, target) in enumerate(todo, 1):
            partial = target.with_suffix(".part")  # an interrupted download never looks complete
            with archive.open(member) as source, open(partial, "wb") as sink:
                shutil.copyfileobj(source, sink)
            partial.replace(target)
            print(f"  [{i}/{len(todo)}] {target.name}", flush=True)
