"""Video reading utilities: uniform frame sampling with OpenCV."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def sample_frames(path: str | Path, num_frames: int = 16, size: int | None = 256) -> np.ndarray:
    """Return `num_frames` RGB frames (uint8, T x H x W x 3) sampled uniformly over the video.

    Frames are resized so the short side equals `size` and centre-cropped to a square,
    which keeps the spectral statistics comparable across resolutions.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    if total > 0:
        idx = np.linspace(0, total - 1, num=min(num_frames, total)).round().astype(int)
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    else:  # some containers do not report a frame count: read sequentially
        while len(frames) < num_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    out = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    if size is not None:
        out = [_resize_center_crop(f, size) for f in out]
    return np.stack(out)


def _resize_center_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / min(h, w)
    nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (nh - size) // 2, (nw - size) // 2
    return img[y0:y0 + size, x0:x0 + size]


def list_videos(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
