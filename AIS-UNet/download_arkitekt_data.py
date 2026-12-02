import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
from arkitekt import connect
from mikro import Mikro


def load_pairs(pairs_csv: Path) -> list[tuple[int, int, str]]:
    pairs = []
    seen_images: dict[int, str] = {}
    seen_masks: dict[int, str] = {}
    seen_pairs = set()

    with pairs_csv.open("r", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_id", "mask_id", "split"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{pairs_csv} must have these columns: image_id,mask_id,split."
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                image_id = int(row["image_id"])
                mask_id = int(row["mask_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid image_id or mask_id on line {line_number} of {pairs_csv}."
                ) from exc
            if image_id <= 0 or mask_id <= 0:
                raise ValueError(f"IDs must be positive on line {line_number} of {pairs_csv}.")

            split = (row.get("split") or "").strip().lower()
            if split not in {"train", "val"}:
                raise ValueError(
                    f"Split on line {line_number} must be 'train' or 'val', got {split!r}."
                )
            if (image_id, mask_id) in seen_pairs:
                raise ValueError(f"Duplicate image/mask pair on line {line_number}.")
            if image_id in seen_images:
                if seen_images[image_id] != split:
                    raise ValueError(f"Image ID {image_id} is assigned to both splits.")
                raise ValueError(f"Image ID {image_id} appears in multiple pairs.")
            if mask_id in seen_masks:
                if seen_masks[mask_id] != split:
                    raise ValueError(f"Mask ID {mask_id} is assigned to both splits.")
                raise ValueError(f"Mask ID {mask_id} appears in multiple pairs.")

            seen_pairs.add((image_id, mask_id))
            seen_images[image_id] = split
            seen_masks[mask_id] = split
            pairs.append((image_id, mask_id, split))

    if not pairs:
        raise ValueError(f"No image/mask pairs found in {pairs_csv}.")
    splits = {split for _, _, split in pairs}
    if splits != {"train", "val"}:
        raise ValueError("Assign at least one image/mask pair to each of train and val.")
    return pairs


def array_from_dataset(dataset) -> np.ndarray:
    data = dataset.xarray_data
    if hasattr(data, "compute"):
        data = data.compute()
    return np.asarray(data.values)


def validate_pair(
    image: np.ndarray, mask: np.ndarray, image_id: int, mask_id: int
) -> np.ndarray:
    mask = np.squeeze(mask)
    if image.ndim not in (3, 4):
        raise ValueError(f"Image {image_id} must be 3D or channel-first 4D; got {image.shape}.")
    if mask.ndim != 3:
        raise ValueError(f"Mask {mask_id} must be a 3D instance-label volume; got {mask.shape}.")
    if image.shape[-3:] != mask.shape:
        raise ValueError(
            f"Image {image_id} spatial shape {image.shape[-3:]} does not match "
            f"mask {mask_id} shape {mask.shape}."
        )
    if not np.issubdtype(mask.dtype, np.integer):
        if not np.isfinite(mask).all() or not np.equal(mask, np.rint(mask)).all():
            raise ValueError(f"Mask {mask_id} must contain finite integer instance IDs.")
        mask = mask.astype(np.int64)
    if np.any(mask < 0):
        raise ValueError(f"Mask {mask_id} contains negative instance IDs.")
    return mask


def write_manifest(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "mask"))
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Arkitekt image/mask pairs and write AIS-UNet manifests."
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        required=True,
        help="CSV with image_id,mask_id,split columns; split must be train or val.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/data"))
    parser.add_argument("--identifier", default="olyssa", help="Arkitekt connection identifier.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite TIFF files or manifests already present in the output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = load_pairs(args.pairs_csv)
    image_dir = args.output_dir / "images"
    mask_dir = args.output_dir / "instances"
    output_paths = [
        image_dir / f"image_{image_id}.tif" for image_id, _, _ in pairs
    ] + [
        mask_dir / f"mask_{mask_id}.tif" for _, mask_id, _ in pairs
    ] + [args.output_dir / "train.csv", args.output_dir / "val.csv"]

    if not args.overwrite:
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Output already exists; choose a different --output-dir or pass --overwrite: "
                + ", ".join(map(str, existing))
            )

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    mikro = connect(Mikro, identifier=args.identifier).enter()

    manifest_rows: dict[str, list[tuple[str, str]]] = {"train": [], "val": []}
    for image_id, mask_id, split in pairs:
        print(f"Downloading image {image_id} and mask {mask_id} ({split})...")
        image_dataset = mikro.get_array_dataset(image_id)
        mask_dataset = mikro.get_array_dataset(mask_id)
        image = array_from_dataset(image_dataset)
        mask = validate_pair(
            image,
            array_from_dataset(mask_dataset),
            image_id,
            mask_id,
        )

        image_relative = Path("images") / f"image_{image_id}.tif"
        mask_relative = Path("instances") / f"mask_{mask_id}.tif"
        tifffile.imwrite(args.output_dir / image_relative, image)
        tifffile.imwrite(args.output_dir / mask_relative, mask)
        manifest_rows[split].append((image_relative.as_posix(), mask_relative.as_posix()))

    write_manifest(args.output_dir / "train.csv", manifest_rows["train"])
    write_manifest(args.output_dir / "val.csv", manifest_rows["val"])
    print(f"Downloaded {len(pairs)} pairs to {args.output_dir}")
    print(f"Train manifest: {args.output_dir / 'train.csv'}")
    print(f"Validation manifest: {args.output_dir / 'val.csv'}")


if __name__ == "__main__":
    main()
