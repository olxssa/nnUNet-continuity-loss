from pathlib import Path
import json
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
if __package__:
    from .preprocessing import instance_ids_to_classes, preprocess_image
else:
    from preprocessing import instance_ids_to_classes, preprocess_image

try:
    import tifffile
except ImportError:
    tifffile = None

try:
    import nibabel as nib
except ImportError:
    nib = None


def load_volume(path: Path) -> np.ndarray:
    """Load .tif/.tiff or .nii.gz as a NumPy array."""
    name = path.name.lower()
    if name.endswith((".tif", ".tiff")):
        if tifffile is None:
            raise ImportError("Install `tifffile` to load TIFF files: pip install tifffile")
        arr = tifffile.imread(str(path))
        return np.asarray(arr)
    if name.endswith(".npy"):
        return np.load(str(path), allow_pickle=False)
    if name.endswith(".npz"):
        with np.load(str(path), allow_pickle=False) as data:
            # Uses the first array key; adjust if your archive uses a named key like "arr_0" or "image"
            return data[data.files[0]]
    if name.endswith((".nii", ".nii.gz")):
        if nib is None:
            raise ImportError("Install `nibabel` to load NIfTI files: pip install nibabel")
        img = nib.load(str(path))
        # get_fdata() returns float64; cast appropriately after loading
        return np.asarray(img.get_fdata())
    raise ValueError(f"Unsupported file format: {path}")


def pad_or_crop_to_patch(
    x: np.ndarray,
    y: np.ndarray,
    patch_size: tuple[int, ...],
    rng: np.random.Generator,
    mode: str = "train",
    fg_bias: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ensure x has shape (C, *spatial) and y has shape (*spatial),
    then pad/crop both to (C, *patch_size) and (*patch_size).
    """
    spatial_ndim = len(patch_size)

    # Ensure channel-first on x: (C, D, H, W) or (C, H, W)
    if x.ndim == spatial_ndim:
        x_c = x[None, ...]
    elif x.ndim == spatial_ndim + 1:
        x_c = x
    else:
        raise ValueError(f"Expected image ndim {spatial_ndim} or {spatial_ndim + 1}, got {x.shape}")

    # Squeeze singleton channel on mask if present -> (*spatial,)
    y_s = np.squeeze(y)
    if y_s.ndim != spatial_ndim:
        raise ValueError(f"Expected mask spatial ndim {spatial_ndim}, got {y_s.shape}")

    c_dim = x_c.shape[0]
    cur_shape = x_c.shape[1:]

    # 1. Pad if any spatial dimension is smaller than patch_size
    pad_widths_x = [(0, 0)]
    pad_widths_y = []
    for cur_d, target_d in zip(cur_shape, patch_size):
        diff = max(0, target_d - cur_d)
        before = diff // 2
        after = diff - before
        pad_widths_x.append((before, after))
        pad_widths_y.append((before, after))

    if any(b > 0 or a > 0 for b, a in pad_widths_y):
        x_c = np.pad(x_c, pad_widths_x, mode="constant", constant_values=0.0)
        y_s = np.pad(y_s, pad_widths_y, mode="constant", constant_values=0)

    padded_shape = x_c.shape[1:]

    # 2. Choose crop start coordinates
    starts = []
    if mode == "val":
        starts = [max(0, (p_d - t_d) // 2) for p_d, t_d in zip(padded_shape, patch_size)]
    else:
        use_fg_center = (rng.random() < fg_bias) and np.any(y_s > 0)
        if use_fg_center:
            fg_coords = np.argwhere(y_s > 0)
            center = fg_coords[int(rng.integers(0, len(fg_coords)))]
            for c_val, p_d, t_d in zip(center, padded_shape, patch_size):
                low = 0
                high = max(0, p_d - t_d)
                start = int(np.clip(c_val - t_d // 2, low, high))
                starts.append(start)
        else:
            starts = [
                int(rng.integers(0, max(1, p_d - t_d + 1))) if p_d > t_d else 0
                for p_d, t_d in zip(padded_shape, patch_size)
            ]

    slices = tuple(slice(s, s + t_d) for s, t_d in zip(starts, patch_size))
    x_patch = x_c[(slice(0, c_dim),) + slices]
    y_patch = y_s[slices]

    return x_patch.astype(np.float32, copy=False), y_patch.astype(np.int64, copy=False)


class RealContinuityDataset(Dataset):
    def __init__(
        self,
        records: list[tuple[Path, Path]],
        patch_size: tuple[int, ...],
        in_channels: int = 1,
        mode: str = "train",
        seed: int = 42,
        fg_bias: float = 0.7,
        clip_percentiles: tuple[float, float] = (0.5, 99.5),
        gaussian_sigma: float = 0.0,
        contrast: str = "none",
        boundary_width: int = 1,
    ) -> None:
        if not records:
            raise ValueError("Dataset records list is empty.")
        self.records = records
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.fg_bias = fg_bias
        self.clip_percentiles = clip_percentiles
        self.gaussian_sigma = gaussian_sigma
        self.contrast = contrast
        self.boundary_width = boundary_width

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.records[idx]

        raw_img = load_volume(img_path)
        raw_mask = load_volume(mask_path)

        norm_img = preprocess_image(
            raw_img,
            clip_percentiles=self.clip_percentiles,
            gaussian_sigma=self.gaussian_sigma,
            contrast=self.contrast,
        )
        class_mask = instance_ids_to_classes(raw_mask, boundary_width=self.boundary_width)
        if norm_img.shape[-class_mask.ndim :] != class_mask.shape:
            raise ValueError(
                f"Image spatial shape {norm_img.shape[-class_mask.ndim :]} does not match "
                f"mask shape {class_mask.shape} for {img_path} and {mask_path}."
            )
        x_patch, y_patch = pad_or_crop_to_patch(
            norm_img,
            class_mask,
            patch_size=self.patch_size,
            rng=self.rng,
            mode=self.mode,
            fg_bias=self.fg_bias,
        )

        # Match `in_channels` if single channel is repeated or multi-channel is provided
        if x_patch.shape[0] != self.in_channels:
            if x_patch.shape[0] == 1 and self.in_channels > 1:
                x_patch = np.repeat(x_patch, self.in_channels, axis=0)
            else:
                raise ValueError(
                    f"Image channel count {x_patch.shape[0]} does not match --in-channels {self.in_channels} for {img_path}"
                )

        return torch.from_numpy(x_patch), torch.from_numpy(y_patch[None, ...])


def load_records_from_manifest(manifest_path: Path) -> list[tuple[Path, Path]]:
    """
    Load (image_path, mask_path) pairs from a CSV (columns: image,mask)
    or JSONL/JSON list of {"image": ..., "mask": ...}.
    """
    base_dir = manifest_path.parent
    records: list[tuple[Path, Path]] = []

    def resolve_p(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (base_dir / p)

    if manifest_path.suffix.lower() == ".csv":
        with manifest_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append((resolve_p(row["image"]), resolve_p(row["mask"])))
    elif manifest_path.suffix.lower() in {".jsonl", ".json"}:
        text = manifest_path.read_text().strip()
        if manifest_path.suffix.lower() == ".jsonl" or text.startswith("{"):
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            items = json.loads(text)
        for item in items:
            records.append((resolve_p(item["image"]), resolve_p(item["mask"])))
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path}")

    return records