"""Extended versions of pi4. They are called like pi4 and return the same geometry keys."""

import hashlib
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from .ba import BAConfig, refine

# Model names for the Pi3 harness (model=<name>); results go to outputs/<name>/
BA_VARIANTS = {
    "pi4x-ba": BAConfig(),
    "pi4x-ba-prior": BAConfig(pose_prior=True),
    "pi4x-ba-prior-focal": BAConfig(pose_prior=True, refine_focal=True),
    "pi4x-ba-prior-depth": BAConfig(pose_prior=True, refine_depth=True),
    "pi4x-ba-prior-focal-depth": BAConfig(pose_prior=True, refine_focal=True, refine_depth=True),
}

CACHE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "cache" / "pi4"

# tracks_3d is left out: it is computed from tracks_2d, local_points and camera_poses
SHARED_KEYS = ("local_points", "camera_poses", "metric_scale", "confidence", "dynamic_mask")
QUERY_KEYS = ("tracks_2d", "visibility", "tracking_confidence", "query_frame")


class CachedPi4:
    """pi4 with tracks from several query frames. Every image sequence is computed once, then read from disk.

    The file name depends on the images, the query frames and the weights, so a changed input is never mixed
    up with an old result. pi4 is only loaded when something is missing. Delete the folder to start over.
    """

    def __init__(self, load: Callable[[], nn.Module], name: str, num_queries: int = 3, cache_dir: Path | None = CACHE_DIR):
        self.load, self.name, self.num_queries, self.cache_dir = load, name, num_queries, cache_dir
        self.model = None

    @classmethod
    def from_pretrained(cls, model_id: str = "yyfz233/Pi4", **kwargs) -> "CachedPi4":
        def load():
            from pi4 import Pi4

            return Pi4.from_pretrained(model_id)

        return cls(load, model_id, **kwargs)

    def pi4(self, images: torch.Tensor, **kwargs) -> dict:
        if self.model is None:
            self.model = self.load().to(images.device).eval()
        return self.model(images, **kwargs)

    def predict(self, images: torch.Tensor) -> list[dict]:
        """images [1,T,3,H,W] in [0,1] -> one prediction per query frame."""
        frames = images.shape[1]
        queries = torch.linspace(0, frames - 1, min(self.num_queries, frames)).round().int().tolist()
        path = None
        if self.cache_dir is not None:
            pixels = (images * 255).round().byte().cpu().contiguous()
            key = hashlib.sha256(f"{self.name} {queries} {tuple(images.shape)}".encode())
            key.update(pixels.numpy().tobytes())
            path = Path(self.cache_dir) / f"{key.hexdigest()[:24]}.pt"
            if path.is_file():
                saved = torch.load(path, map_location=images.device, weights_only=True)
                return [{**saved["shared"], **tracks} for tracks in saved["queries"]]

        shared, tracks = None, []
        for query in queries:
            prediction = self.pi4(images, query_frame=query)
            # geometry and motion mask do not depend on the query frame
            shared = shared or {key: prediction[key] for key in SHARED_KEYS}
            tracks.append({key: prediction[key] for key in QUERY_KEYS})
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.tmp")  # an interrupted run leaves no broken file
            torch.save({"shared": shared, "queries": tracks}, partial)
            partial.replace(path)
        return [{**shared, **t} for t in tracks]


class Pi4BA(nn.Module):
    """pi4 followed by bundle adjustment. `variant`: a name from BA_VARIANTS."""

    def __init__(self, pi4: CachedPi4, config: BAConfig):
        super().__init__()
        self.pi4, self.config = pi4, config

    @classmethod
    def from_pretrained(cls, model_id: str = "yyfz233/Pi4", variant: str = "pi4x-ba", **overrides) -> "Pi4BA":
        if variant not in BA_VARIANTS:
            raise ValueError(f"unknown variant {variant}; choose from {list(BA_VARIANTS)}")
        return cls(CachedPi4.from_pretrained(model_id), replace(BA_VARIANTS[variant], **overrides))

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> dict:
        if images.shape[1] < 2:  # nothing to track, and only one camera
            return self.pi4.pi4(images)
        refined, _, _ = refine(self.pi4.predict(images), self.config)
        return refined
