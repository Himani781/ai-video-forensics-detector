"""Temporal-consistency features.

Frame-wise generators and face-swap pipelines often process each frame (nearly) independently,
which produces flicker and unnatural motion. We measure it in two complementary spaces:
pixel motion (dense optical flow) and semantic drift (cosine distance between consecutive
transformer embeddings).
"""
from __future__ import annotations

import cv2
import numpy as np

from .spectral import to_gray


def flow_features(frames: np.ndarray) -> np.ndarray:
    """Stats of Farneback optical flow magnitude and of the flow-compensated residual."""
    if len(frames) < 2:
        return np.zeros(6, dtype=np.float32)
    grays = [to_gray(f).astype(np.uint8) for f in frames]
    mags, residuals = [], []
    h, w = grays[0].shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for a, b in zip(grays[:-1], grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(np.linalg.norm(flow, axis=-1).mean())
        # Warp b back onto a; what the motion model cannot explain is "flicker".
        warped = cv2.remap(b, grid_x + flow[..., 0], grid_y + flow[..., 1], cv2.INTER_LINEAR)
        residuals.append(np.abs(warped.astype(np.float32) - a.astype(np.float32)).mean())
    mags, residuals = np.array(mags), np.array(residuals)
    return np.array([mags.mean(), mags.std(), residuals.mean(), residuals.std(),
                     residuals.max(), (residuals / (mags + 1e-3)).mean()], dtype=np.float32)


def embedding_drift(emb: np.ndarray) -> np.ndarray:
    """Stats of cosine distance between consecutive L2-normalised frame embeddings."""
    if len(emb) < 2:
        return np.zeros(4, dtype=np.float32)
    d = 1.0 - (emb[:-1] * emb[1:]).sum(1)
    second = np.abs(np.diff(d)) if len(d) > 1 else np.zeros(1)
    return np.array([d.mean(), d.std(), d.max(), second.mean()], dtype=np.float32)
