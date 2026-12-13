"""Command-line interface.

    avfd extract --real data/real --fake data/fake --out train.npz
    avfd train   --features train.npz --model detector.joblib
    avfd eval    --features test.npz  --model detector.joblib [--ablation-train train.npz]
    avfd predict --model detector.joblib clip1.mp4 clip2.mp4
"""
from __future__ import annotations

import argparse
import json

from .backbone import FrameEncoder
from .classifier import Detector, ablation, evaluate
from .features import extract_video, load_features, save_features
from .video_io import list_videos


def _encoder(args):
    return FrameEncoder.from_pretrained(args.backbone)


def cmd_extract(args):
    enc = _encoder(args)
    feats, labels, names = [], [], []
    for label, folder in ((0, args.real), (1, args.fake)):
        for p in list_videos(folder):
            try:
                feats.append(extract_video(p, enc, args.frames))
            except (IOError, ValueError) as e:
                print(f"skip {p}: {e}")
                continue
            labels.append(label)
            names.append(str(p))
            print(f"[{len(feats)}] {'fake' if label else 'real'}  {p}")
    save_features(args.out, feats, labels, names)
    print(f"saved {len(feats)} videos -> {args.out}")


def cmd_train(args):
    feats, y, _ = load_features(args.features)
    det = Detector(args.streams.split(","), C=args.C).fit(feats, y)
    det.save(args.model)
    print(f"trained on {len(y)} videos (streams={det.streams}) -> {args.model}")


def cmd_eval(args):
    feats, y, _ = load_features(args.features)
    det = Detector.load(args.model)
    report = {"model": evaluate(y, det.predict_proba(feats))}
    if args.ablation_train:
        tr, ytr, _ = load_features(args.ablation_train)
        report["ablation"] = ablation(tr, ytr, feats, y)
    print(json.dumps(report, indent=2))


def cmd_predict(args):
    enc, det = _encoder(args), Detector.load(args.model)
    for v in args.videos:
        p = det.predict_proba([extract_video(v, enc, args.frames)])[0]
        print(f"{v}\tP(fake)={p:.3f}\t{'FAKE' if p >= 0.5 else 'REAL'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="avfd", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="openai/clip-vit-base-patch32")
    ap.add_argument("--frames", type=int, default=16)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract"); p.add_argument("--real", required=True)
    p.add_argument("--fake", required=True); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("train"); p.add_argument("--features", required=True)
    p.add_argument("--model", required=True); p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--streams", default="semantic,spectral,temporal")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval"); p.add_argument("--features", required=True)
    p.add_argument("--model", required=True); p.add_argument("--ablation-train")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("predict"); p.add_argument("--model", required=True)
    p.add_argument("videos", nargs="+"); p.set_defaults(fn=cmd_predict)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
