# AI-Generated Video Forensics Detector

A prototype for telling **real videos** from **AI-generated or manipulated ones** (deepfakes, text-to-video, frame-wise edits). It combines three independent kinds of evidence and trains only a light linear probe on top, so it is cheap to retrain when a new generator appears.

| Stream | What it measures | Why it helps |
|---|---|---|
| **Semantic** | Frozen **CLIP / ViT transformer** embeddings per frame (mean + std) | Linear probes on frozen CLIP features generalise to unseen generators ([Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174)) |
| **Spectral** | Azimuthally averaged log-power **FFT spectrum** + high-frequency energy ratio | Up-sampling layers in generators leave periodic high-frequency traces ([Durall et al., CVPR 2020](https://arxiv.org/abs/2003.01826)) |
| **Temporal** | Optical-flow-compensated residual (flicker) + **embedding drift** between consecutive frames | Frame-wise generation and face swaps break natural motion consistency |

```
video ──► uniform frame sampling ──┬──► CLIP/ViT encoder ──► semantic stats ─┐
                                   ├──► FFT azimuthal profile ─► spectral ───┼─► StandardScaler + LogReg ─► P(fake)
                                   └──► optical flow + drift ──► temporal ───┘
```

This builds on my earlier work on video forgery detection and the **VLFD** dataset. Here the focus is on content produced by generative models.

## Install

```bash
git clone https://github.com/Himani781/ai-video-forensics-detector.git
cd ai-video-forensics-detector
pip install -e ".[dev]"
```

## Usage

Put videos in two folders (sub-folders are fine), for example `data/train/real` and `data/train/fake`.

```bash
# 1. Extract features (downloads openai/clip-vit-base-patch32 on first run)
avfd extract --real data/train/real --fake data/train/fake --out train.npz
avfd extract --real data/test/real  --fake data/test/fake  --out test.npz

# 2. Train the probe
avfd train --features train.npz --model detector.joblib

# 3. Evaluate, with a per-stream ablation
avfd eval --features test.npz --model detector.joblib --ablation-train train.npz

# 4. Score new clips
avfd predict --model detector.joblib suspicious.mp4
```

Any Hugging Face vision transformer works with `--backbone`, e.g. `--backbone google/vit-base-patch16-224` or a larger CLIP such as `openai/clip-vit-large-patch14`.

## Suggested datasets

- **FaceForensics++** (face manipulation): train on one method, test on the others to measure cross-method generalisation
- **GenVideo / GenVidBench** (text-to-video generators)
- **VLFD** (inter-frame forgery), for traditional tampering

## Results

| Train → Test | Semantic | Spectral | Temporal | All |
|---|---|---|---|---|
| _to be filled_ | | | | |

`avfd eval --ablation-train` prints this table (AUC / AP / accuracy) directly.

## Tests

```bash
pytest -q
```

The tests use synthetic clips and a tiny randomly initialised ViT, so they run offline in a few seconds on CPU.

## Roadmap

- [ ] Replace the linear probe with a small temporal transformer over frame tokens
- [ ] Diffusion-reconstruction error ([DIRE](https://arxiv.org/abs/2303.09295)) as a fourth stream
- [ ] Grad-CAM / patch-level heat maps for explainable forensic reports
- [ ] Gradio demo

## Citation

If you use this code, please cite the repository and the VLFD dataset paper.

## License

MIT
