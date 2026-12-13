"""End-to-end tests on synthetic videos. No downloads: a tiny randomly initialised ViT stands in
for CLIP, so the tests check the plumbing, not detection accuracy."""
import cv2
import numpy as np
import pytest
import torch
from transformers import ViTConfig, ViTModel

from avfd.backbone import FrameEncoder
from avfd.classifier import Detector, ablation, evaluate
from avfd.features import extract_from_frames, extract_video, load_features, save_features
from avfd.spectral import azimuthal_spectrum, spectral_features
from avfd.temporal import embedding_drift, flow_features
from avfd.video_io import sample_frames

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    cfg = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=64)
    return FrameEncoder(ViTModel(cfg), image_size=32, device="cpu")


def smooth_clip(t=8, s=64):
    """'Real': a textured scene drifting smoothly."""
    base = cv2.GaussianBlur(rng.integers(0, 255, (s * 2, s * 2, 3), dtype=np.uint8), (7, 7), 0)
    return np.stack([base[i:i + s, i:i + s] for i in range(t)])


def flicker_clip(t=8, s=64):
    """'Fake': same kind of content but with a periodic up-sampling grid and frame flicker."""
    frames = smooth_clip(t, s).astype(np.int16)
    grid = np.zeros((s, s, 1), np.int16); grid[::2, ::2] = 40
    noise = rng.integers(-30, 30, (t, 1, 1, 1))
    return np.clip(frames + grid + noise, 0, 255).astype(np.uint8)


def test_spectrum_shape_and_norm():
    prof = azimuthal_spectrum(rng.random((64, 64)), n_bins=32)
    assert prof.shape == (32,) and abs(prof.mean()) < 1e-6


def test_grid_artifact_raises_high_freq_energy():
    real, fake = smooth_clip(), flicker_clip()
    assert spectral_features(fake)[-2] > spectral_features(real)[-2]


def test_temporal_features():
    assert flow_features(smooth_clip()).shape == (6,)
    emb = rng.normal(size=(5, 8)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    assert embedding_drift(emb).shape == (4,)


def test_video_roundtrip(tmp_path, encoder):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for f in smooth_clip(12):
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    frames = sample_frames(path, num_frames=6, size=48)
    assert frames.shape == (6, 48, 48, 3)
    assert extract_video(path, encoder, num_frames=6).vector().ndim == 1


def test_train_eval_save_load(tmp_path, encoder):
    feats = [extract_from_frames(smooth_clip(), encoder) for _ in range(10)] + \
            [extract_from_frames(flicker_clip(), encoder) for _ in range(10)]
    y = np.array([0] * 10 + [1] * 10)
    save_features(tmp_path / "f.npz", feats, y, [str(i) for i in range(20)])
    feats2, y2, _ = load_features(tmp_path / "f.npz")
    det = Detector().fit(feats2[::2], y2[::2])
    det.save(tmp_path / "m.joblib")
    scores = Detector.load(tmp_path / "m.joblib").predict_proba(feats2[1::2])
    rep = evaluate(y2[1::2], scores)
    assert rep["auc"] > 0.9  # synthetic task is easy; this checks the plumbing
    assert set(ablation(feats2[::2], y2[::2], feats2[1::2], y2[1::2])) == \
        {"semantic", "spectral", "temporal", "semantic+spectral+temporal"}
