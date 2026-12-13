"""Frequency-domain artefact features.

Generative up-sampling layers (transposed convolutions, pixel shuffles, VAE decoders) leave
periodic traces that show up as anomalies in the high-frequency part of the image spectrum
(Durall et al., CVPR 2020; Frank et al., ICML 2020). We summarise each frame by the
azimuthally averaged log power spectrum, which is a 1-D, rotation-invariant signature.
"""
from __future__ import annotations

import numpy as np


def azimuthal_spectrum(gray: np.ndarray, n_bins: int = 64) -> np.ndarray:
    """1-D azimuthal average of the log power spectrum of a grayscale image (float, H x W)."""
    g = gray.astype(np.float64)
    g = g - g.mean()
    # Hann window reduces spectral leakage caused by image borders.
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    f = np.fft.fftshift(np.fft.fft2(g * win))
    power = np.log1p(np.abs(f) ** 2)

    h, w = power.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2)
    r_norm = r / r.max()
    bins = np.minimum((r_norm * n_bins).astype(int), n_bins - 1)
    sums = np.bincount(bins.ravel(), weights=power.ravel(), minlength=n_bins)
    counts = np.bincount(bins.ravel(), minlength=n_bins)
    prof = sums / np.maximum(counts, 1)
    # Normalise so the profile describes spectral *shape*, not global contrast.
    return (prof - prof.mean()) / (prof.std() + 1e-8)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def spectral_features(frames: np.ndarray, n_bins: int = 64) -> np.ndarray:
    """Video-level spectral feature: mean and std of per-frame profiles, plus the
    high-frequency energy ratio (last quarter of the profile vs. the rest)."""
    profs = np.stack([azimuthal_spectrum(to_gray(f), n_bins) for f in frames])
    mean, std = profs.mean(0), profs.std(0)
    q = n_bins // 4
    hf_ratio = profs[:, -q:].mean(1) - profs[:, :-q].mean(1)
    return np.concatenate([mean, std, [hf_ratio.mean(), hf_ratio.std()]]).astype(np.float32)
