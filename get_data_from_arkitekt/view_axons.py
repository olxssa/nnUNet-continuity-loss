from pathlib import Path
from magicgui import magicgui
import matplotlib.pyplot as plt
import napari
import numpy as np
import pandas as pd
from skimage.io import imread
import tifffile

from napari.utils.notifications import show_info


DATASET_DIR = Path("/Users/olyssa/Downloads/dataset")


def load_binary_mask(mask_path: Path) -> np.ndarray:
    binary_labels = imread(mask_path)
    if binary_labels.dtype == bool:
        return binary_labels.astype(np.uint8)
    return (binary_labels > 0).astype(np.uint8)


def load_swc_as_paths_by_object(filepath: Path, color_by="object"):
    cols = ["id", "type", "x", "y", "z", "radius", "parent"]
    df = pd.read_csv(filepath, comment="#", sep=r"\s+", names=cols)
    df["id"] = df["id"].astype(int)
    df["parent"] = df["parent"].astype(int)
    df["type"] = df["type"].astype(int)

    # Map node ID -> (z, y, x)
    coords = {
        int(row.id): np.array([row.z, row.y, row.x], dtype=float)
        for _, row in df.iterrows()
    }

    # Assign a unique object/tree ID starting at each root (parent == -1)
    children_map = {}
    roots = []
    for _, row in df.iterrows():
        nid = int(row.id)
        pid = int(row.parent)
        if pid == -1 or pid not in coords:
            roots.append(nid)
        else:
            children_map.setdefault(pid, []).append(nid)

    node_to_object = {}
    stack = [(root_id, obj_idx) for obj_idx, root_id in enumerate(roots)]
    while stack:
        nid, obj_idx = stack.pop()
        node_to_object[nid] = obj_idx
        for cid in children_map.get(nid, []):
            stack.append((cid, obj_idx))

    node_to_type = dict(zip(df["id"], df["type"]))

    segments = []
    group_keys = []
    for _, row in df.iterrows():
        nid = int(row.id)
        pid = int(row.parent)
        if pid != -1 and pid in coords:
            segments.append(np.array([coords[pid], coords[nid]]))
            if color_by == "type":
                group_keys.append(node_to_type.get(nid, 0))
            else:
                group_keys.append(node_to_object.get(nid, 0))

    return segments, group_keys

def print_swc_3d_status(filepath: Path, segments: list[np.ndarray], label: str = ""):
    cols = ["id", "type", "x", "y", "z", "radius", "parent"]
    df = pd.read_csv(filepath, comment="#", sep=r"\s+", names=cols)

    z_vals = df["z"].to_numpy(dtype=float)
    z_span = float(z_vals.max() - z_vals.min()) if len(z_vals) else 0.0
    has_non_zero_z = bool(np.any(~np.isclose(z_vals, 0.0)))
    has_varying_z = not np.isclose(z_span, 0.0)

    is_3d_coords = has_non_zero_z or has_varying_z
    is_3d_arrays = bool(segments) and all(seg.ndim == 2 and seg.shape[1] == 3 for seg in segments)

    print(
        f"[{label or filepath.name}] 3D={is_3d_coords} "
        f"(z range: {z_vals.min():.3f} to {z_vals.max():.3f}, span={z_span:.3f}, "
        f"non-zero z={has_non_zero_z}, varying z={has_varying_z}, 3-col segments={is_3d_arrays})"
    )
    # Inside print_swc_3d_status (or load_sample_data):
    msg = f"[{label or filepath.name}] 3D={is_3d_coords} (z: {z_vals.min():.2f}..{z_vals.max():.2f})"
    print(msg)       # Prints to terminal/console
    show_info(msg)   # Pops up a toast notification inside the napari window

def make_color_palette(keys, cmap_name="tab10"):
    if not keys:
        return np.empty((0, 4), dtype=float)
    unique_keys = sorted(set(keys))
    cmap = plt.get_cmap(cmap_name, max(len(unique_keys), 1))
    key_to_rgba = {
        k: cmap(i % cmap.N) for i, k in enumerate(unique_keys)
    }
    return np.array([key_to_rgba[k] for k in keys], dtype=float)


def load_sample_data(nr: int, color_by="object"):
    tag = f"{nr:02d}"
    tiff_path = DATASET_DIR / "Images- TIFF" / f"{tag}.tif"
    mask_path = DATASET_DIR / "Labels- binary" / f"{tag}.tif"
    swc_path = DATASET_DIR / "Labels- tracing" / f"{tag}.swc"

    image_stack = tifffile.imread(tiff_path)
    binary_labels = load_binary_mask(mask_path)
    swc_paths, swc_groups = load_swc_as_paths_by_object(swc_path, color_by=color_by)
    edge_colors = make_color_palette(swc_groups, cmap_name="tab20")

    print_swc_3d_status(swc_path, swc_paths, label=f"Sample {tag}")

    return image_stack, binary_labels, swc_paths, swc_groups, edge_colors


viewer = napari.Viewer(ndisplay=3)

# Initial load for 01
image_stack, binary_labels, swc_paths, swc_groups, edge_colors = load_sample_data(1)

img_layer = viewer.add_image(
    image_stack,
    name="Axons (3D TIFF)",
    colormap="gray",
    blending="additive",
)

lbl_layer = viewer.add_labels(
    binary_labels,
    name="Binary Segmentation",
    opacity=0.4,
)

shp_layer = viewer.add_shapes(
    swc_paths,
    shape_type="path",
    edge_width=1.5,
    edge_color=edge_colors,
    name="SWC Tracing",
    features={"object_id": swc_groups},
)


@magicgui(
    sample={
        "widget_type": "ComboBox",
        "choices": [f"{i:02d}" for i in range(1, 21)],
        "label": "Sample (01-20)",
    },
    auto_call=True,
)
def sample_selector(sample: str = "01"):
    nr = int(sample)
    new_img, new_lbl, new_paths, new_groups, new_colors = load_sample_data(nr)

    img_layer.data = new_img
    lbl_layer.data = new_lbl

    # Replace shapes cleanly without duplicating the layer
    shp_layer.data = []
    if new_paths:
        shp_layer.add_paths(
            new_paths,
            edge_width=1.5,
            edge_color=new_colors,
        )
    shp_layer.features = {"object_id": new_groups}
    viewer.reset_view()


viewer.window.add_dock_widget(sample_selector, area="right")

napari.run()