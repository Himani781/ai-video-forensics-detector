"""Controlled synthetic benchmark for the three evidence streams (offline, CPU, a few minutes).

REAL clips   : a 1/f ("natural-image-like") texture filmed by a smoothly panning, slightly shaking
               hand-held camera, with sensor noise; half of them are down- and re-scaled, as real
               footage often is.
FAKE clips   : the same kind of scene passed through a simulated generator, which
               (a) renders at half resolution and up-samples by zero-insertion + blur (as transposed
                   convolutions do), leaving a periodic high-frequency fingerprint, and
               (b) renders frames independently, so a small random per-frame offset and brightness
                   jitter appear (temporal flicker).
Artefact strength is drawn at random per clip and every clip is JPEG re-compressed at a random quality,
so the task is not trivially separable.

The semantic stream uses a tiny RANDOMLY INITIALISED ViT here (no downloads), so its number is a floor,
not a measurement of CLIP. This is a sanity check of the pipeline and of what each stream captures, not
a claim about real-world accuracy. See the README for real-dataset benchmarks.

    python experiments/synthetic_benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avfd.backbone import FrameEncoder  # noqa: E402
from avfd.classifier import ablation  # noqa: E402
from avfd.features import extract_from_frames  # noqa: E402

SIZE, FRAMES, N_PER_CLASS = 96, 12, 80
rng = np.random.default_rng(0)


def pink_texture(size: int) -> np.ndarray:
    """Colour texture with a 1/f amplitude spectrum, like natural images."""
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    amp = 1.0 / np.maximum(np.hypot(fx, fy), 1.0 / size)
    chans = []
    for _ in range(3):
        phase = np.exp(2j * np.pi * rng.random((size, size)))
        img = np.real(np.fft.ifft2(amp * phase))
        chans.append((img - img.mean()) / (img.std() + 1e-8))
    img = np.stack(chans, -1) * 40 + 128
    return np.clip(img, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def upsample_generator(img: np.ndarray, strength: float) -> np.ndarray:
    """Half-resolution render, then zero-insertion up-sampling + blur (checkerboard fingerprint)."""
    small = cv2.resize(img, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
    up = np.zeros((SIZE, SIZE, 3), np.float32)
    up[::2, ::2] = small * 4
    smooth = cv2.GaussianBlur(up, (5, 5), 1.0)
    clean = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return np.clip((1 - strength) * clean + strength * smooth, 0, 255).astype(np.uint8)


def make_clip(fake: bool, q_range=(70, 95)) -> np.ndarray:
    big = pink_texture(SIZE * 2)
    vx, vy = rng.uniform(-3, 3, 2)
    strength = rng.uniform(0.03, 0.25)
    jitter = rng.uniform(0.1, 0.6)
    resized_real = rng.random() < 0.5  # real footage is often down-/re-scaled too
    shake = np.cumsum(rng.normal(0, 0.35, (FRAMES, 2)), 0)  # smooth hand-held camera shake
    frames = []
    for t in range(FRAMES):
        x, y = SIZE / 2 + vx * t + shake[t, 0], SIZE / 2 + vy * t + shake[t, 1]
        if fake:  # independent per-frame rendering -> small positional and brightness flicker
            x, y = x + rng.normal(0, jitter), y + rng.normal(0, jitter)
        m = np.float32([[1, 0, -x], [0, 1, -y]])
        f = cv2.warpAffine(big, m, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
        if fake:
            f = upsample_generator(f, strength)
            f = np.clip(f.astype(np.int16) + int(rng.normal(0, 1)), 0, 255).astype(np.uint8)
        elif resized_real:
            small = cv2.resize(f, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
            f = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        f = np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)  # sensor noise
        frames.append(jpeg(f, int(rng.integers(*q_range))))
    return np.stack(frames)


def main():
    torch.manual_seed(0)
    cfg = ViTConfig(image_size=64, patch_size=8, hidden_size=64, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=128)
    enc = FrameEncoder(ViTModel(cfg), image_size=64, device="cpu")
    def dataset(n, q_range):
        feats, labels = [], []
        for _ in range(n):
            for y in (0, 1):
                feats.append(extract_from_frames(make_clip(bool(y), q_range), enc)); labels.append(y)
        return feats, np.array(labels)

    train, y_train = dataset(N_PER_CLASS, (70, 95))
    test, y_test = dataset(N_PER_CLASS // 2, (70, 95))
    test_hq, y_hq = dataset(N_PER_CLASS // 2, (30, 50))   # unseen, heavier compression
    rep = {"matched (JPEG 70-95)": ablation(train, y_train, test, y_test),
           "unseen compression (JPEG 30-50)": ablation(train, y_train, test_hq, y_hq)}
    print("| Streams | " + " | ".join(f"AUC / Acc, {k}" for k in rep) + " |")
    print("|---|" + "---|" * len(rep))
    for stream in rep["matched (JPEG 70-95)"]:
        cells = [f"{rep[k][stream]['auc']:.3f} / {rep[k][stream]['acc']:.3f}" for k in rep]
        print(f"| {stream} | " + " | ".join(cells) + " |")
    print(f"\n{len(train)} training clips; {len(test)} + {len(test_hq)} test clips "
          f"({FRAMES} frames, {SIZE}x{SIZE}), seed 0.")
    Path("synthetic_results.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
