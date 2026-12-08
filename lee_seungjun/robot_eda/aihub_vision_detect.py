"""Train YOLO on RobotArm and report validation or locked test metrics."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from ultralytics import YOLO, settings


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    args.output.mkdir(parents=True, exist_ok=False)
    settings.update({"sync": False})
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    model = YOLO(str(args.weights))
    batches = []

    def epoch_end(trainer):
        if trainer.epoch >= trainer.epochs or (batches and batches[-1]["epoch"] >= trainer.epoch + 1):
            return
        batches.append({"epoch": trainer.epoch + 1, "elapsed_seconds": monotonic() - start,
                        "batch_size": trainer.batch_size,
                        "peak_cuda_mib": torch.cuda.max_memory_reserved() / 2**20})

    if args.epochs:
        model.add_callback("on_fit_epoch_end", epoch_end)
        model.train(data=str(args.dataset), imgsz=args.imgsz, epochs=args.epochs,
                    device=0, batch=args.batch, workers=args.workers, amp=True,
                    seed=42, cache=False, project=str(args.output), name="fit",
                    patience=5, plots=True, verbose=False)
        model = YOLO(str(args.output / "fit/weights/best.pt"))
    metrics = model.val(data=str(args.dataset), imgsz=args.imgsz, device=0, batch=16,
                        split=args.split, workers=args.workers, project=str(args.output),
                        name=args.split, plots=True, verbose=False)
    summary = {
        "weights": str(args.weights), "dataset": str(args.dataset), "epoch_times": batches,
        "role": args.split, "images": int(metrics.nt_per_image.max()),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "latency_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
        "seconds": monotonic() - start, "peak_cuda_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
    }
    if hasattr(metrics, "seg"):
        summary["mask"] = {name: float(getattr(metrics.seg, attr)) for name, attr in
                           (("precision", "mp"), ("recall", "mr"), ("mAP50", "map50"),
                            ("mAP50_95", "map"))}
    (args.output / "detector.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    config = parser.parse_args()
    if config.split == "test" and config.epochs:
        parser.error("Test requires frozen weights and --epochs 0")
    run(config)
