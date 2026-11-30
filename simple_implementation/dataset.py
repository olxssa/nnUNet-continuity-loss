from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticContinuityDataset(Dataset):
    """
    Generates synthetic 2D or 3D volumes containing smooth sinusoidal/helical
    tubes so continuity and centerline overlap can be tested without external data.
    """

    def __init__(
        self,
        num_samples: int = 32,
        spatial_dims: int = 3,
        patch_size: Tuple[int, ...] = (64, 64, 64),
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.spatial_dims = spatial_dims
        self.patch_size = patch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(int(self.rng.integers(0, 1_000_000)) + idx)
        shape = self.patch_size
        mask = np.zeros(shape, dtype=np.int64)

        coords = [np.linspace(-1.0, 1.0, s, dtype=np.float32) for s in shape]
        grid = np.meshgrid(*coords, indexing="ij")

        # Create a continuous curve across the volume
        t = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        phase = float(rng.uniform(0, 2 * np.pi))
        freq = float(rng.uniform(1.5, 3.0))
        radius = float(rng.uniform(0.04, 0.07))

        if self.spatial_dims == 3:
            cx = 0.4 * np.sin(freq * np.pi * t + phase)
            cy = 0.4 * np.cos(freq * np.pi * t + phase)
            cz = t * 0.85
            pts = np.stack([cx, cy, cz], axis=-1)  # (256, 3)
            # Sample distance from grid to curve via coarse stride for fast synthetic generation
            stride = 2
            sub_grid = np.stack([g[::stride, ::stride, ::stride] for g in grid], axis=-1)
            flat_g = sub_grid.reshape(-1, 3)
            dists = np.linalg.norm(flat_g[:, None, :] - pts[None, :, :], axis=-1).min(axis=1)
            sub_mask = (dists.reshape(sub_grid.shape[:-1]) <= radius).astype(np.int64)
            mask[::stride, ::stride, ::stride] = sub_mask
        else:
            cx = t * 0.85
            cy = 0.45 * np.sin(freq * np.pi * t + phase)
            pts = np.stack([cx, cy], axis=-1)
            sub_grid = np.stack([g[::2, ::2] for g in grid], axis=-1)
            flat_g = sub_grid.reshape(-1, 2)
            dists = np.linalg.norm(flat_g[:, None, :] - pts[None, :, :], axis=-1).min(axis=1)
            sub_mask = (dists.reshape(sub_grid.shape[:-1]) <= radius).astype(np.int64)
            mask[::2, ::2] = sub_mask

        noise = rng.normal(0.0, 0.35, size=shape).astype(np.float32)
        image = mask.astype(np.float32) * 2.0 + noise

        return (
            torch.from_numpy(image).unsqueeze(0),  # (1, *shape)
            torch.from_numpy(mask),               # (*shape)
        )