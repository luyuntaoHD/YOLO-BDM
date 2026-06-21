# -*- coding: utf-8 -*-
"""Train the local dual-modal detector models."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))
os.environ.setdefault("RANK", "-1")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "-1")

from ultralytics import MultiModalRTDETR, MultiModalYOLO


def str2bool(value):
    """Parse flexible boolean CLI values."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MultiModal YOLO11 model.")
    parser.add_argument(
        "--weights",
        type=str,
        default="yaml/yolo11-dual-ghv2-imTA.yaml",
        help="Path to the dual-stream model yaml or checkpoint.",
    )
    parser.add_argument("--data", type=str, default="data_reviewer.yaml", help="Path to the multimodal dataset yaml.")
    parser.add_argument("--epoch", type=int, default=100, help="Number of epochs.")
    parser.add_argument("--batch", type=int, default=32, help="Batch size.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--device", type=str, default="0", help="Training device.")
    parser.add_argument("--name", type=str, default="weights", help="Run name.")
    parser.add_argument("--project", type=str, default="runs/weights", help="Run project directory.")
    parser.add_argument("--optimizer", type=str, default="SGD", help="Optimizer name.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--single_cls", type=str2bool, default=False, help="Single-class mode.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument(
        "--imuiou",
        "--uiou",
        dest="imuiou",
        type=str2bool,
        default=False,
        help="Whether to enable improved UIoU loss.",
    )
    parser.add_argument("--eiou", type=str2bool, default=False, help="Whether to enable EIoU loss.")
    parser.add_argument("--mpdiou", type=str2bool, default=False, help="Whether to enable MPDIoU loss.")
    parser.add_argument("--focal", type=str2bool, default=False, help="Whether to enable Focal Loss.")
    parser.add_argument("--vfl", type=str2bool, default=False, help="Whether to enable Varifocal Loss.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of the training dataset to use.")
    parser.add_argument("--exist_ok", type=str2bool, default=False, help="Reuse an existing run directory.")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to a last.pt checkpoint for resuming an interrupted run.",
    )
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience.")
    parser.add_argument("--plots", type=str2bool, default=True, help="Save training plots.")
    parser.add_argument("--amp", type=str2bool, default=False, help="Use automatic mixed precision.")
    return parser


def resolve_model_kind(model_source: str) -> str:
    """Route training to the appropriate detector family."""
    text = str(model_source).lower()
    if "torchvision_retinanet" in text:
        return "retinanet"
    if "rtdetr" in text:
        return "rtdetr"
    return "yolo"


def train_multimodal(args: argparse.Namespace) -> None:
    print("=" * 60)
    print("Dual-modal detector training")
    print("=" * 60)
    print(f"model: {args.resume if args.resume else args.weights}")
    print(f"data: {args.data}")
    print(f"epochs: {args.epoch}")
    print(f"batch: {args.batch}")
    print(f"device: {args.device}")
    print(f"project: {args.project}")
    print(f"name: {args.name}")
    print("=" * 60)

    model_source = args.resume if args.resume else args.weights
    kind = resolve_model_kind(model_source)
    if kind == "retinanet":
        raise RuntimeError("RetinaNet must be trained via scripts/train_retinanet_multimodal.py, not 2_train.py.")
    model = MultiModalRTDETR(model_source) if kind == "rtdetr" else MultiModalYOLO(model_source)
    model.train(
        data=args.data,
        epochs=args.epoch,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        name=args.name,
        optimizer=args.optimizer,
        seed=args.seed,
        single_cls=args.single_cls,
        imgsz=args.imgsz,
        lr0=args.lr0,
        project=args.project,
        verbose=True,
        amp=args.amp,
        uiou=args.imuiou,
        eiou=args.eiou,
        mpdiou=args.mpdiou,
        focal=args.focal,
        vfl=args.vfl,
        fraction=args.fraction,
        exist_ok=args.exist_ok,
        resume=args.resume if args.resume else False,
        patience=args.patience,
        plots=args.plots,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    train_multimodal(args)


if __name__ == "__main__":
    main()
