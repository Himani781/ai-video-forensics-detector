"""Assemble one feature vector per video from the three evidence streams."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backbone import FrameEncoder
from .spectral import spectral_features
from .temporal import embedding_drift, flow_features
from .video_io import sample_frames

STREAMS = ("semantic", "spectral", "temporal")


@dataclass
class VideoFeatures:
    semantic: np.ndarray   # mean + std of frame embeddings (transformer)
    spectral: np.ndarray   # azimuthal FFT profile stats
    temporal: np.ndarray   # optical-flow residual + embedding drift

    def vector(self, streams=STREAMS) -> np.ndarray:
        return np.concatenate([getattr(self, s) for s in streams])


def extract_from_frames(frames: np.ndarray, encoder: FrameEncoder) -> VideoFeatures:
    emb = encoder.encode(frames)
    semantic = np.concatenate([emb.mean(0), emb.std(0)])
    temporal = np.concatenate([flow_features(frames), embedding_drift(emb)])
    return VideoFeatures(semantic=semantic, spectral=spectral_features(frames), temporal=temporal)


def extract_video(path: str | Path, encoder: FrameEncoder, num_frames: int = 16) -> VideoFeatures:
    return extract_from_frames(sample_frames(path, num_frames=num_frames), encoder)


def stack(feats: list[VideoFeatures], streams=STREAMS) -> np.ndarray:
    return np.stack([f.vector(streams) for f in feats])


def save_features(path: str | Path, feats: list[VideoFeatures], labels, names) -> None:
    np.savez_compressed(path,
                        semantic=np.stack([f.semantic for f in feats]),
                        spectral=np.stack([f.spectral for f in feats]),
                        temporal=np.stack([f.temporal for f in feats]),
                        labels=np.asarray(labels), names=np.asarray(names))


def load_features(path: str | Path):
    d = np.load(path, allow_pickle=False)
    feats = [VideoFeatures(d["semantic"][i], d["spectral"][i], d["temporal"][i])
             for i in range(len(d["labels"]))]
    return feats, d["labels"], d["names"]
