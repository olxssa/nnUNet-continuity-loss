import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import RealContinuityDataset, load_records_from_manifest
from losses import DeepSupervisionContinuityLoss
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
        y = y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        preds = logits.float().argmax(dim=1)

        # Foreground class 1 Dice
        fg_c = 1 if num_classes > 1 else 0
        p_fg = (preds == fg_c).float()
        y_fg = (y == fg_c).float()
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
    parser.add_argument("--spatial-dims", type=int, default=3, choices=[2, 3])
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--continuity-weight", type=float, default=0.5)
    parser.add_argument("--fg-bias", type=float, default=0.7)
    parser.add_argument("--patch-size", type=int, nargs="+", default=None)
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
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
    device = resolve_device(args.device)

    if device.type == "mps":
        # Avoid silent MPS fallback errors on unsupported ops when testing
        torch.mps.empty_cache()

    if args.patch_size is None:
        patch_size = (64, 64, 64) if args.spatial_dims == 3 else (128, 128)
    else:
        patch_size = tuple(args.patch_size)
        if len(patch_size) != args.spatial_dims:
            raise ValueError("--patch-size length must match --spatial-dims.")

    train_records = load_records_from_manifest(args.train_manifest)
    val_records = load_records_from_manifest(args.val_manifest)

    train_ds = RealContinuityDataset(
        records=train_records,
        patch_size=patch_size,
        in_channels=args.in_channels,
        mode="train",
        seed=10,
        fg_bias=args.fg_bias,
    )
    val_ds = RealContinuityDataset(
        records=val_records,
        patch_size=patch_size,
        in_channels=args.in_channels,
        mode="val",
        seed=20,
        fg_bias=args.fg_bias,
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

    features = (32, 64, 128, 256) if args.spatial_dims == 3 else (32, 64, 128, 256, 320)
    model = nnUNetContinuity(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        spatial_dims=args.spatial_dims,
        features=features,
        deep_supervision=True,
    ).to(device)

    criterion = DeepSupervisionContinuityLoss(
        num_classes=args.num_classes,
        spatial_dims=args.spatial_dims,
        continuity_weight=args.continuity_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    use_amp = (device.type in {"cuda", "mps"}) and (args.amp_dtype != "none")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    # GradScaler is only used with CUDA float16; MPS does not require it
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0

    print(f"Using device: {device} | AMP: {use_amp} ({args.amp_dtype}) | Patch: {patch_size}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                preds = model(x)
                loss = criterion(preds, y)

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
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "args": vars(args),
                },
                args.save_dir / "best_model.pt",
            )


if __name__ == "__main__":
    main()