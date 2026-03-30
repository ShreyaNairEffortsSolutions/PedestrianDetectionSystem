"""
YOLOv8 Training Script - Pedestrian & Vehicle Detection
========================================================
Optimised for maximum accuracy on RTX 5060 Ti (17 GB) within 12 hours.

Usage:
    python train.py                                   # defaults: YOLOv8l, 100 epochs
    python train.py --model yolov8m.pt --epochs 80    # lighter model
    python train.py --resume                          # resume from last checkpoint
    python train.py --finetune best.pt --epochs 50    # fine-tune existing weights

Checkpoints are saved every 5 epochs under runs/detect/<name>/weights/epochN.pt
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from ultralytics import YOLO


def get_device_info():
    """Return device string and a short summary."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return "0", f"CUDA - {name} ({vram:.1f} GB)"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple MPS"
    return "cpu", "CPU (no GPU detected - training will be slower)"


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for pedestrian-vehicle detection")
    parser.add_argument("--model",    default="yolov8m.pt",  help="Pretrained model (n/s/m/l/x)")
    parser.add_argument("--finetune", default=None,          help="Fine-tune from these weights")
    parser.add_argument("--data",     default="data.yaml",   help="Dataset config file")
    parser.add_argument("--epochs",   type=int, default=110, help="Training epochs")
    parser.add_argument("--batch",    type=int, default=16,  help="Batch size")
    parser.add_argument("--imgsz",    type=int, default=640, help="Image size")
    parser.add_argument("--workers",  type=int, default=4,   help="Dataloader workers")
    parser.add_argument("--resume",   action="store_true",   help="Resume from last checkpoint")
    parser.add_argument("--freeze",   type=int, default=0,   help="Freeze first N layers")
    parser.add_argument("--name",     default="ped_vehicle_v3", help="Run name")
    args = parser.parse_args()

    device_str, device_info = get_device_info()

    # Validate data.yaml exists
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] {data_path} not found. Run download_bdd100k.py first.")
        sys.exit(1)

    batch_display = str(args.batch)

    print("\n" + "=" * 62)
    print("  YOLOv8 Training - Pedestrian & Vehicle Detection (v3)")
    print("-" * 62)
    print(f"  Device     : {device_info}")
    print(f"  Model      : {args.finetune or args.model}")
    print(f"  Data       : {data_path}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch      : {batch_display}")
    print(f"  ImgSize    : {args.imgsz}")
    print(f"  Checkpoint : every 5 epochs")
    if args.freeze:
        print(f"  Freeze     : first {args.freeze} layers")
    print("=" * 62 + "\n")

    # ── Load model ────────────────────────────────────────────────────────
    if args.resume:
        last_pt = Path("runs/detect") / args.name / "weights" / "last.pt"
        if last_pt.exists():
            print(f"[INFO] Resuming from {last_pt}")
            model = YOLO(str(last_pt))
        else:
            print(f"[WARN] No checkpoint at {last_pt}, starting fresh.")
            model = YOLO(args.model)
    elif args.finetune:
        ft_path = Path(args.finetune)
        if ft_path.exists():
            print(f"[INFO] Fine-tuning from {ft_path}")
            model = YOLO(str(ft_path))
        else:
            print(f"[ERROR] {ft_path} not found")
            sys.exit(1)
    else:
        model = YOLO(args.model)

    # ── Free VRAM before training ─────────────────────────────────────────
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ── Train ─────────────────────────────────────────────────────────────
    start_time = time.time()

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,           # -1 = auto-detect optimal batch size
        imgsz=args.imgsz,
        device=device_str,
        workers=args.workers,
        name=args.name,

        # Optimiser & schedule
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,                   # cosine decay to lr0 * 0.01
        warmup_epochs=5,
        warmup_bias_lr=0.1,
        cos_lr=True,

        # Augmentations (strong — maximise generalisation)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.15,
        scale=0.5,
        shear=2.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,

        # Regularisation
        weight_decay=0.0005,
        dropout=0.0,
        label_smoothing=0.02,
        nbs=64,                     # nominal batch size for LR scaling

        # Freeze backbone layers if requested
        freeze=args.freeze if args.freeze > 0 else None,

        # Checkpoints & early stopping
        save=True,
        save_period=5,              # checkpoint every 5 epochs
        patience=50,                # very patient — don't stop early

        # Mixed precision
        amp=True,

        # Misc
        plots=True,
        verbose=True,
        exist_ok=True,
        resume=args.resume,
        close_mosaic=15,            # disable mosaic for last 15 epochs
    )

    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes = remainder // 60
    print(f"\n  Training finished in {hours}h {minutes}m")

    # ── Final validation with TTA ─────────────────────────────────────────
    print("\n-- Final validation (with TTA) --")
    best_pt = Path("runs/detect") / args.name / "weights" / "best.pt"
    if best_pt.exists():
        val_model = YOLO(str(best_pt))

        # Standard validation
        metrics = val_model.val(data=str(data_path), imgsz=args.imgsz, device=device_str)
        print(f"\n  [Standard]")
        print(f"  mAP50     = {metrics.box.map50:.4f}")
        print(f"  mAP50-95  = {metrics.box.map:.4f}")
        print(f"  Precision = {metrics.box.mp:.4f}")
        print(f"  Recall    = {metrics.box.mr:.4f}")

        # TTA validation (augmented inference for best metrics)
        metrics_tta = val_model.val(
            data=str(data_path), imgsz=args.imgsz, device=device_str, augment=True
        )
        print(f"\n  [With TTA]")
        print(f"  mAP50     = {metrics_tta.box.map50:.4f}")
        print(f"  mAP50-95  = {metrics_tta.box.map:.4f}")
        print(f"  Precision = {metrics_tta.box.mp:.4f}")
        print(f"  Recall    = {metrics_tta.box.mr:.4f}")

        # Copy best weights to project root
        import shutil
        dest = Path("best_ped_vehicle.pt")
        shutil.copy2(best_pt, dest)
        print(f"\n  Best weights copied -> {dest.resolve()}")
    else:
        print("  [WARN] best.pt not found after training.")

    print("\n  Training complete. Run inference with:")
    print(f"    python majpjt.py --model best_ped_vehicle.pt --video YOUR_VIDEO.mp4\n")


if __name__ == "__main__":
    main()
