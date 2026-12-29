"""Extended versions of pi4. They are called like pi4 and return the same geometry keys."""

import torch
from torch import nn

from .ba import BAConfig, refine


class Pi4BA(nn.Module):
    """pi4x-ba: pi4 followed by bundle adjustment of the camera poses.

    Runs pi4 `num_queries` times on the same images, tracking a different frame each time, so it is about
    that many times slower than pi4 plus the bundle adjustment.
    """

    def __init__(self, pi4: nn.Module, num_queries: int = 3, config: BAConfig | None = None):
        super().__init__()
        self.pi4 = pi4
        self.num_queries = num_queries
        self.config = config or BAConfig()

    @classmethod
    def from_pretrained(cls, model_id: str = "yyfz233/Pi4", **kwargs) -> "Pi4BA":
        from pi4 import Pi4

        return cls(Pi4.from_pretrained(model_id), **kwargs)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> dict:
        frames = images.shape[1]
        if frames < 2:  # nothing to track, and only one camera
            return self.pi4(images)
        queries = torch.linspace(0, frames - 1, min(self.num_queries, frames)).round().int()
        predictions = [self.pi4(images, query_frame=q) for q in queries.tolist()]
        refined, _, _ = refine(predictions, self.config)
        return refined
