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
    smooth: float = 1e-5,
) -> float:
    model.eval()
    inter_sum = 0.0
    union_sum = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1)

        # Foreground class 1 Dice
        fg_c = 1 if num_classes > 1 else 0
        p_fg = (preds == fg_c).float()
        y_fg = (y == fg_c).float()
        inter_sum += (p_fg * y_fg).sum().item()
        union_sum += (p_fg.sum() + y_fg.sum()).item()

    return (2.0 * inter_sum + smooth) / (union_sum + smooth)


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
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--continuity-weight", type=float, default=0.5)
    parser.add_argument("--fg-bias", type=float, default=0.7)
    parser.add_argument("--patch-size", type=int, nargs="+", default=None)
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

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

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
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
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                preds = model(x)
                loss = criterion(preds, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        avg_loss = running_loss / max(len(train_loader), 1)
        val_dice = evaluate_dice(model, val_loader, device, num_classes=args.num_classes)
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