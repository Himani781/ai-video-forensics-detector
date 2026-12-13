# AI-Generated Video Forensics Detector

A prototype for telling **real videos** from **AI-generated or manipulated ones** (deepfakes, text-to-video, frame-wise edits). It combines three independent kinds of evidence and trains only a light linear probe on top, so it is cheap to retrain when a new generator appears.

| Stream | What it measures | Why it helps |
|---|---|---|
| **Semantic** | Frozen **CLIP / ViT transformer** embeddings per frame (mean + std) | Linear probes on frozen CLIP features generalise to unseen generators ([Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174)) |
| **Spectral** | Azimuthally averaged log-power **FFT spectrum** + high-frequency energy ratio | Up-sampling layers in generators leave periodic high-frequency traces ([Durall et al., CVPR 2020](https://arxiv.org/abs/2003.01826)) |
| **Temporal** | Optical-flow-compensated residual (flicker) + **embedding drift** between consecutive frames | Frame-wise generation and face swaps break natural motion consistency |

## Architecture

```mermaid
flowchart LR
    V["Input video<br/>(any length, any resolution)"] --> S["Uniform frame sampling<br/>T = 16 frames<br/>resize short side + centre crop 256×256"]

    subgraph SEM["① Semantic stream (transformer)"]
        direction TB
        E1["Resize 224×224 · CLIP normalisation"] --> E2["Frozen CLIP ViT-B/32<br/>12 transformer blocks · 32×32 patches"]
        E2 --> E3["Projected image embedding<br/>512-d per frame, L2-normalised"]
        E3 --> E4["Mean ‖ Std over frames<br/><b>1024-d</b>"]
    end

    subgraph SPEC["② Spectral stream (frequency forensics)"]
        direction TB
        F1["Grayscale · Hann window"] --> F2["2-D FFT → log power spectrum"]
        F2 --> F3["Azimuthal average<br/>64 radial bins, z-normalised"]
        F3 --> F4["Mean ‖ Std profile + high-freq ratio<br/><b>130-d</b>"]
    end

    subgraph TEMP["③ Temporal stream (consistency)"]
        direction TB
        T1["Farnebäck dense optical flow<br/>between consecutive frames"] --> T2["Warp t+1 → t<br/>flow-compensated residual"]
        T2 --> T3["Flow + residual stats<br/>6-d"]
        E3 -. "frame embeddings" .-> T4["Embedding drift<br/>1 − cos(e_t, e_t+1)<br/>4-d"]
        T3 --> T5["<b>10-d</b>"]
        T4 --> T5
    end

    S --> E1
    S --> F1
    S --> T1
    E4 --> C["Concatenate<br/>1164-d"]
    F4 --> C
    T5 --> C
    C --> N["StandardScaler"] --> L["Logistic regression probe<br/>L2, class-balanced"] --> P(["P(fake)"])
```

Only the probe is trained (about 1.2k weights), so retraining for a new generator takes seconds and needs few labelled videos. The backbone stays frozen, which is what makes CLIP features transfer across generators.

### Training and evaluation workflow

```mermaid
flowchart LR
    R["data/train/real"] --> X["avfd extract"]
    F["data/train/fake"] --> X
    X --> N1[("train.npz<br/>per-stream features")]
    N1 --> TR["avfd train"] --> M[("detector.joblib")]
    TE["data/test/{real,fake}"] --> X2["avfd extract"] --> N2[("test.npz")]
    N2 --> EV["avfd eval --ablation-train"]
    M --> EV
    N1 --> EV
    EV --> REP["AUC · AP · Accuracy<br/>per stream and fused"]
    M --> PR["avfd predict clip.mp4"] --> OUT["P(fake) per clip"]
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

### Controlled synthetic benchmark (reproducible)

`python experiments/synthetic_benchmark.py` runs offline on CPU in a few minutes. It generates real clips (1/f natural-image textures, smooth hand-held camera motion, sensor noise, half of them re-scaled) and fake clips (the same scenes passed through a simulated generator: half-resolution rendering, zero-insertion up-sampling and independent per-frame rendering, with a random and mostly weak artefact strength). Every clip is JPEG-compressed. The model is trained on JPEG quality 70–95 and also tested on heavier, unseen compression.

| Streams | AUC / Acc, matched (JPEG 70–95) | AUC / Acc, unseen compression (JPEG 30–50) |
|---|---|---|
| semantic\* | 0.663 / 0.613 | 0.628 / 0.613 |
| spectral | 0.836 / 0.762 | 0.803 / 0.588 |
| temporal | 0.962 / 0.900 | 0.960 / 0.838 |
| semantic + spectral + temporal | 0.946 / 0.887 | 0.922 / 0.838 |

160 training / 80 + 80 test clips, 12 frames, 96×96, seed 0.

\* Offline, the semantic stream uses a tiny **randomly initialised** ViT, so its row is a lower bound and says nothing about CLIP. With random features it adds noise to the fusion, which is why "all streams" is slightly below "temporal" here. On real data, the pretrained CLIP features are expected to carry most of the signal.

**What this shows:** each forensic stream picks up the artefact it was designed for. Temporal consistency is the most robust to unseen compression, and the spectral stream's accuracy drops most under heavy JPEG, because compression removes the same high frequencies where generator fingerprints live. That is a known weakness of frequency-based detectors, reproduced here.

> These are **synthetic sanity-check results**, not real-world accuracy.

### Real-dataset benchmarks (in progress)

| Train → Test | Semantic (CLIP) | Spectral | Temporal | All |
|---|---|---|---|---|
| FF++ (Deepfakes) → FF++ (Deepfakes) | | | | |
| FF++ (Deepfakes) → FF++ (FaceSwap, Face2Face, NeuralTextures) | | | | |
| FF++ → Celeb-DF v2 | | | | |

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
