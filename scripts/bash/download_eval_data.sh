#!/bin/bash
# Download the small evaluation datasets into data/ (on the cluster: a link to /cluster/5X/<user>/pi4-data).
#
#   bash <path>/download_eval_data.sh sintel nrgbd segtrackv2     # pick any of them
#   bash <path>/download_eval_data.sh tracking                    # optional, see below
#
# Run it inside a session (salloc), not on the login node.
set -euo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"   # repo root, wherever this script lives
CHECK="$(find "$ROOT/scripts" -name check_datasets.py | head -1)"
DATA="$ROOT/data"
mkdir -p "$DATA"

# The cluster's system CA list (Ubuntu 20.04) is too old for some servers (e.g. Oregon State).
# Use the up-to-date certifi bundle from the project env when available; certificates are still verified.
CA="$(cd "$ROOT" && uv run --quiet python -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"
WGET=(wget -nc)
[ -n "$CA" ] && [ -f "$CA" ] && WGET+=(--ca-certificate="$CA")

sintel() {  # mono depth, video depth, camera trajectory (ATE/RPE) - ~2 GB
  mkdir -p "$DATA/sintel" && cd "$DATA/sintel"
  "${WGET[@]}" http://files.is.tue.mpg.de/sintel/MPI-Sintel-training_images.zip
  "${WGET[@]}" http://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip
  unzip -qn MPI-Sintel-training_images.zip && unzip -qn MPI-Sintel-depth-training-20150305.zip
  rm -f MPI-Sintel-*.zip
  (cd "$ROOT" && uv run python "$CHECK" sintel) || true
}

nrgbd() {  # multiview reconstruction (Acc / Comp / NC) - one zip, no preprocessing
  mkdir -p "$DATA/nrgbd_tmp" && cd "$DATA/nrgbd_tmp"
  "${WGET[@]}" http://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip
  unzip -qn neural_rgbd_data.zip && rm -f neural_rgbd_data.zip
  # the harness wants data/nrgbd/<scene>/{images,depth,poses.txt}: find the folder that holds the scenes
  scene_root="$(dirname "$(dirname "$(find . -name poses.txt | head -1)")")"   # "." if scenes sit at the top
  cd "$DATA" && rm -rf "$DATA/nrgbd"
  if [ "$scene_root" = "." ]; then
    mv "$DATA/nrgbd_tmp" "$DATA/nrgbd"
  else
    mv "$DATA/nrgbd_tmp/$scene_root" "$DATA/nrgbd" && rm -rf "$DATA/nrgbd_tmp"
  fi
  (cd "$ROOT" && uv run python "$CHECK" nrgbd) || true
}

segtrackv2() {  # moving-object segmentation (J / F / J&F) - ~200 MB
  mkdir -p "$DATA/segtrackv2" && cd "$DATA/segtrackv2"
  "${WGET[@]}" https://web.engr.oregonstate.edu/~lif/SegTrack2/SegTrackv2.zip
  unzip -qn SegTrackv2.zip && rm -f SegTrackv2.zip
  (cd "$ROOT" && uv run python "$CHECK" segtrackv2) || true
}

tracking() {  # 2D/3D tracking (APD / AJ): Track4World's released subsets.
  # The full zip is 31.5 GB (it also holds flow and point-cloud sets). This reads the zip's index over
  # HTTP and extracts only the three 3D-tracking folders the paper uses (ADT, PointOdyssey, PStudio).
  mkdir -p "$DATA/track4world" && cd "$DATA/track4world"
  uv run --no-project --with remotezip python - << 'EOF'
from remotezip import RemoteZip
url = "https://huggingface.co/TencentARC/Track4World/resolve/main/evaluation_datasets.zip"
want = ("adt_mini", "po_mini", "pstudio_mini")
with RemoteZip(url) as z:
    names = [n for n in z.namelist() if any(f"/{w}/" in f"/{n}" for w in want)]
    print(f"extracting {len(names)} files ...")
    for n in names:
        z.extract(n, ".")
EOF
  (cd "$ROOT" && uv run python "$CHECK" tracking) || true
}

[ $# -eq 0 ] && { echo "usage: $0 sintel nrgbd segtrackv2 [tracking]"; exit 1; }
for ds in "$@"; do echo "=== $ds"; "$ds"; done