import numpy as np
from scipy import ndimage


def _process_channels(image: np.ndarray, operation) -> np.ndarray:
    if image.ndim == 3:
        return operation(image)
    if image.ndim == 4:
        return np.stack([operation(channel) for channel in image], axis=0)
    raise ValueError(f"Expected a 3D volume or channel-first 4D image, got {image.shape}")


def preprocess_image(
    image: np.ndarray,
    clip_percentiles: tuple[float, float] = (0.5, 99.5),
    gaussian_sigma: float = 0.0,
    contrast: str = "none",
) -> np.ndarray:
    """Clip outliers, optionally smooth/enhance contrast, then z-normalize per channel."""
    image = np.asarray(image, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values.")
    if not 0 <= clip_percentiles[0] < clip_percentiles[1] <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100.")
    if gaussian_sigma < 0:
        raise ValueError("gaussian_sigma must be non-negative.")
    if contrast not in {"none", "clahe"}:
        raise ValueError("contrast must be 'none' or 'clahe'.")

    def normalize(volume: np.ndarray) -> np.ndarray:
        low, high = np.percentile(volume, clip_percentiles)
        volume = np.clip(volume, low, high)
        if gaussian_sigma:
            volume = ndimage.gaussian_filter(volume, sigma=gaussian_sigma)
        if contrast == "clahe":
            from skimage.exposure import equalize_adapthist

            volume_range = float(volume.max() - volume.min())
            if volume_range > 0:
                volume = equalize_adapthist((volume - volume.min()) / volume_range).astype(np.float32)
        mean = float(volume.mean())
        std = float(volume.std())
        if std < 1e-6:
            return np.zeros_like(volume, dtype=np.float32)
        return ((volume - mean) / std).astype(np.float32, copy=False)

    return _process_channels(image, normalize).astype(np.float32, copy=False)


def instance_ids_to_classes(mask: np.ndarray, boundary_width: int = 1) -> np.ndarray:
    """Convert integer instance IDs to background/interior/contact-boundary classes."""
    mask = np.squeeze(np.asarray(mask))
    if mask.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D instance mask, got {mask.shape}")
    if boundary_width < 1:
        raise ValueError("boundary_width must be at least 1.")
    if not np.isfinite(mask).all() or not np.equal(mask, np.rint(mask)).all():
        raise ValueError("Instance masks must contain finite integer IDs.")
    mask = mask.astype(np.int64, copy=False)
    if np.any(mask < 0):
        raise ValueError("Instance IDs must be non-negative; zero is background.")

    interface = np.zeros(mask.shape, dtype=bool)
    for axis in range(mask.ndim):
        left = [slice(None)] * mask.ndim
        right = [slice(None)] * mask.ndim
        left[axis] = slice(1, None)
        right[axis] = slice(None, -1)
        left_mask = mask[tuple(left)]
        right_mask = mask[tuple(right)]
        touching = (left_mask > 0) & (right_mask > 0) & (left_mask != right_mask)
        interface[tuple(left)] |= touching
        interface[tuple(right)] |= touching

    if boundary_width > 1 and interface.any():
        interface = ndimage.binary_dilation(interface, iterations=boundary_width - 1) & (mask > 0)

    classes = np.zeros(mask.shape, dtype=np.uint8)
    classes[mask > 0] = 1
    classes[interface] = 2
    return classes


def instances_from_prediction(
    class_map: np.ndarray,
    spacing: tuple[float, ...] | None = None,
    minimum_size: int = 1,
) -> np.ndarray:
    """Split predicted foreground using learned contact boundaries and watershed."""
    from skimage.segmentation import watershed

    class_map = np.squeeze(np.asarray(class_map))
    if class_map.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D class map, got {class_map.shape}")
    if minimum_size < 1:
        raise ValueError("minimum_size must be at least 1.")
    if spacing is not None and (len(spacing) != class_map.ndim or any(v <= 0 for v in spacing)):
        raise ValueError("spacing must contain one positive value per spatial axis.")

    foreground = class_map > 0
    if not foreground.any():
        return np.zeros(class_map.shape, dtype=np.int32)

    distance = ndimage.distance_transform_edt(foreground, sampling=spacing)
    interior = foreground & (class_map != 2)
    markers, marker_count = ndimage.label(interior)
    if marker_count == 0:
        markers, marker_count = ndimage.label(foreground)
    if marker_count == 0:
        return np.zeros(class_map.shape, dtype=np.int32)

    boundary = class_map == 2
    elevation = -distance + boundary.astype(np.float32) * max(float(distance.max()), 1.0)
    labels = watershed(elevation, markers=markers, mask=foreground, watershed_line=True)
    counts = np.bincount(labels.ravel())
    keep = counts >= minimum_size
    keep[0] = False
    labels = np.where(keep[labels], labels, 0)

    result = np.zeros(labels.shape, dtype=np.int32)
    new_ids = np.unique(labels)
    new_ids = new_ids[new_ids > 0]
    for new_id, old_id in enumerate(new_ids, start=1):
        result[labels == old_id] = new_id
    return result
