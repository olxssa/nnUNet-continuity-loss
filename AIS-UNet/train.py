import argparse
import os
from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if __package__:
    from .dataset import RealContinuityDataset, load_records_from_manifest
    from .losses import LOSS_CHOICES, build_training_loss, targets_for_deep_supervision
    from .model import nnUNetContinuity
else:
    from dataset import RealContinuityDataset, load_records_from_manifest
    from losses import LOSS_CHOICES, build_training_loss, targets_for_deep_supervision
    from model import nnUNetContinuity


@torch.no_grad()
def evaluate_dice(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
    smooth: float = 1e-5,
) -> float:
    model.eval()
    inter_sum = 0.0
    union_sum = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)[:, 0]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        preds = logits.float().argmax(dim=1)

        p_fg = (preds > 0).float()
        y_fg = (y > 0).float()
        inter_sum += (p_fg * y_fg).sum().item()
        union_sum += (p_fg.sum() + y_fg.sum()).item()

    return (2.0 * inter_sum + smooth) / (union_sum + smooth)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_arg == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but it is not available in this PyTorch build or on this device.")
    return torch.device(device_arg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train nnU-Net with continuity loss.")
    parser.add_argument(
        "--train-manifest",
        type=Path,
        required=True,
        help="Path to CSV/JSON/JSONL manifest with image and mask paths for training.",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        required=True,
        help="Path to CSV/JSON/JSONL manifest with image and mask paths for validation.",
    )
    parser.add_argument("--spatial-dims", type=int, default=3, choices=[3])
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=3, help="Must be 3: background, AIS interior, contact boundary.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="DC_and_clDC_and_CE_loss")
    parser.add_argument("--topology-weight", type=float, default=1.0)
    parser.add_argument("--fg-bias", type=float, default=0.7)
    parser.add_argument("--patch-size", type=int, nargs="+", default=None)
    parser.add_argument("--snake-conv", action="store_true", help="Enable dynamic snake convolution at the bottleneck (3D only).")
    parser.add_argument("--self-attention", action="store_true", help="Enable 1D axial self-attention at the bottleneck.")
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--clip-percentiles", type=float, nargs=2, default=(0.5, 99.5), metavar=("LOW", "HIGH"))
    parser.add_argument("--gaussian-sigma", type=float, default=0.0, help="Optional preprocessing Gaussian sigma in voxels.")
    parser.add_argument("--contrast", choices=["none", "clahe"], default="none")
    parser.add_argument("--boundary-width", type=int, default=1, help="Contact boundary thickness in voxels.")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a checkpoint created by this script.")
    parser.add_argument("--pause-file", type=Path, default=None, help="Wait at epoch boundaries while this file exists.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "none"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_classes != 3:
        raise ValueError("--num-classes must be 3 for background, AIS interior, and contact boundary.")
    if args.attention_heads < 1:
        raise ValueError("--attention-heads must be positive.")
    if args.boundary_width < 1:
        raise ValueError("--boundary-width must be at least 1.")
    device = resolve_device(args.device)

    if device.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        torch.mps.empty_cache()
        if "topo" in args.loss:
            raise ValueError(
                "Topology losses are not supported for MPS training in this implementation; "
                "use a Dice/CE or Dice/clDice/CE objective with --device mps."
            )

    if args.patch_size is None:
        patch_size = (64, 64, 64)
    else:
        patch_size = tuple(args.patch_size)
        if len(patch_size) != args.spatial_dims:
            raise ValueError("--patch-size length must match --spatial-dims.")

    train_records = load_records_from_manifest(args.train_manifest)
    val_records = load_records_from_manifest(args.val_manifest)

    preprocessing = {
        "clip_percentiles": tuple(args.clip_percentiles),
        "gaussian_sigma": args.gaussian_sigma,
        "contrast": args.contrast,
        "boundary_width": args.boundary_width,
    }
    train_ds = RealContinuityDataset(
        records=train_records,
        patch_size=patch_size,
        in_channels=args.in_channels,
        mode="train",
        seed=10,
        fg_bias=args.fg_bias,
        **preprocessing,
    )
    val_ds = RealContinuityDataset(
        records=val_records,
        patch_size=patch_size,
        in_channels=args.in_channels,
        mode="val",
        seed=20,
        fg_bias=args.fg_bias,
        **preprocessing,
    )

    persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=persistent,
    )

    features = (32, 64, 128, 256)
    model = nnUNetContinuity(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        spatial_dims=args.spatial_dims,
        features=features,
        deep_supervision=True,
        use_snake_conv=args.snake_conv,
        use_self_attention=args.self_attention,
        attention_heads=args.attention_heads,
    ).to(device)

    criterion = build_training_loss(
        loss_name=args.loss,
        num_classes=args.num_classes,
        topology_weight=args.topology_weight,
        deep_supervision_stages=len(features) - 1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # PyTorch MPS autocast is unsupported for nnU-Net-style training; keep MPS on float32.
    use_amp = (device.type == "cuda") and (args.amp_dtype != "none")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    # GradScaler is only used with CUDA float16; MPS does not require it
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scaler.is_enabled() and checkpoint.get("scaler_state") is not None:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint["best_dice"])

    print(
        f"Using device: {device} | AMP: {use_amp} ({args.amp_dtype}) | "
        f"Patch: {patch_size} | Loss: {args.loss}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(x)
                stage_logits = output[1] if isinstance(output, tuple) else [output]
                stage_targets = targets_for_deep_supervision(
                    y, stage_logits, args.num_classes, args.loss
                )
                loss = criterion(stage_logits, stage_targets)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()

        if device.type == "mps":
            torch.mps.synchronize()

        avg_loss = running_loss / max(len(train_loader), 1)
        val_dice = evaluate_dice(
            model,
            val_loader,
            device,
            num_classes=args.num_classes,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {avg_loss:.4f} | Val FG Dice: {val_dice:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            best_checkpoint = True
        else:
            best_checkpoint = False

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            "val_dice": val_dice,
            "best_dice": best_dice,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        }
        torch.save(checkpoint, args.save_dir / "latest_model.pt")
        if best_checkpoint:
            torch.save(checkpoint, args.save_dir / "best_model.pt")

        if args.pause_file is not None and args.pause_file.exists() and epoch < args.epochs:
            print(f"Paused after epoch {epoch}; remove {args.pause_file} to continue.")
            while args.pause_file.exists():
                time.sleep(1)
            print("Pause file removed; resuming training.")


if __name__ == "__main__":
    main()