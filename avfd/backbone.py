"""Frozen transformer backbone (CLIP / ViT) used as a universal feature extractor.

Following Ojha et al. (CVPR 2023, "Towards Universal Fake Image Detectors"), a linear probe on
frozen CLIP-ViT features generalises to unseen generators far better than a CNN trained end to end,
because the backbone was never fitted to one generator's artefacts.
"""
from __future__ import annotations

import numpy as np
import torch

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class FrameEncoder:
    """Wraps a Hugging Face vision transformer and returns one L2-normalised embedding per frame."""

    def __init__(self, model: torch.nn.Module, image_size: int = 224,
                 mean=CLIP_MEAN, std=CLIP_STD, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.image_size = image_size
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    @classmethod
    def from_pretrained(cls, name: str = "openai/clip-vit-base-patch32", **kw) -> "FrameEncoder":
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(name)
        if cfg.model_type == "clip":
            from transformers import CLIPVisionModelWithProjection
            model = CLIPVisionModelWithProjection.from_pretrained(name)
            size = cfg.vision_config.image_size
        else:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(name)
            size = getattr(cfg, "image_size", 224)
            kw.setdefault("mean", (0.5, 0.5, 0.5))
            kw.setdefault("std", (0.5, 0.5, 0.5))
        return cls(model, image_size=size, **kw)

    def _preprocess(self, frames: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(self.image_size, self.image_size),
                                            mode="bilinear", align_corners=False, antialias=True)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        outs = []
        for i in range(0, len(frames), batch_size):
            x = self._preprocess(frames[i:i + batch_size]).to(self.device)
            out = self.model(pixel_values=x)
            if hasattr(out, "image_embeds") and out.image_embeds is not None:
                emb = out.image_embeds
            elif getattr(out, "pooler_output", None) is not None:
                emb = out.pooler_output
            else:
                emb = out.last_hidden_state[:, 0]  # CLS token
            outs.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
        return torch.cat(outs).numpy().astype(np.float32)
