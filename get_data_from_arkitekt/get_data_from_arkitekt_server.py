#%%
from arkitekt import connect
from mikro import Mikro
import xarray as xr
import tifffile

#%%
mikro = connect(Mikro, identifier="olyssa", reauth=True).enter()
img = mikro.get_array_dataset(1)
mask = mikro.get_array_dataset(670)

# %%
img.shape, mask.shape
# %%
print(type(img))
print([attr for attr in dir(img) if not attr.startswith("_")])

# %%
print(img.annotations)
# %%
# Plot a slice of the mask
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(20, 20))
plt.imshow(mask.xarray_data.sel(z=2), cmap='tab20') # img.xarray_data.sel(c=1, z=1).compute()


# %%
# Calculate distance transform of instance labels
import numpy as np
import xarray as xr
from scipy.ndimage import distance_transform_edt, find_objects

def instance_edt(labels: np.ndarray, sampling=None) -> np.ndarray:
    dist_map = np.zeros(labels.shape, dtype=np.float32)
    slices = find_objects(labels)  # Bounding boxes for fast iteration
    
    for label_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        # Pad slice by 1 voxel so object edges touching the bbox border see 0s
        padded_slc = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(slc, labels.shape)
        )
        mask = (labels[padded_slc] == label_id)
        edt = distance_transform_edt(mask, sampling=sampling)
        
        # Write back only where this label exists
        dist_map[padded_slc][mask] = edt[mask]
        
    return dist_map

distance_map = xr.apply_ufunc(
    instance_edt,
    mask.xarray_data,
    kwargs={"sampling": (1.0, 1.0, 1.0)},  # (z, y, x) voxel sizes
    dask="parallelized",
    output_dtypes=[np.float32],
)

fig, ax = plt.subplots(figsize=(20, 20))
plt.imshow(distance_map.sel(z=2), cmap='gist_earth')  
plt.colorbar(label='Distance (microns)')

# %%
# Convert instance labels to 3-class map (background, interior, touching boundary)
import numpy as np
import xarray as xr
from scipy.ndimage import maximum_filter, minimum_filter, generate_binary_structure

def labels_to_3class(labels: np.ndarray, connectivity: int = 1) -> np.ndarray:
    """
    Convert 3D integer instance masks to:
      0: background
      1: instance interior (including edges touching background)
      2: touching-instance boundary
    
    connectivity: 1 for 6-connected (faces), 2 for 18-connected, 3 for 26-connected (corners)
    """
    struct = generate_binary_structure(rank=labels.ndim, connectivity=connectivity)
    fg = labels > 0

    # Find max label ID in the local neighborhood
    max_neighbor = maximum_filter(labels, footprint=struct)

    # Mask out background (0) when finding the minimum neighbor ID so background
    # doesn't disguise a touching boundary between two higher-ID instances
    fg_only = np.where(fg, labels, np.iinfo(labels.dtype).max)
    min_neighbor = minimum_filter(fg_only, footprint=struct)

    # Touching boundary: foreground voxel where local min and max foreground IDs differ
    touching_boundary = fg & (max_neighbor != min_neighbor)

    out = np.zeros(labels.shape, dtype=np.uint8)
    out[fg] = 1
    out[touching_boundary] = 2
    return out

three_class_map = xr.apply_ufunc(
    labels_to_3class,
    mask.xarray_data,
    kwargs={"connectivity": 1},  # Use 1 for 2-voxel thick boundaries, 3 for thicker 26-connected boundaries
    dask="parallelized",
    output_dtypes=[np.uint8],
)

fig, ax = plt.subplots(figsize=(20, 20))
plt.imshow(three_class_map.sel(z=2), cmap='gist_earth')  
plt.colorbar(label='Class')

# %%
for name, arr in [
    ("img", img),
    ("mask", mask),
    ("distance_map", distance_map),
    ("three_class_map", three_class_map),
]:
    print(name, type(arr), arr[0].shape if isinstance(arr, tuple) else getattr(arr, "shape", None))

# %%
# Visualize in napari
import napari

viewer = napari.Viewer(ndisplay=2)  # use ndisplay=3 for volumetric/3D view

viewer.add_image(
    img.xarray_data,
    name="img",
    colormap="gray",
)

viewer.add_image(
    distance_map,
    name="distance_map",
    colormap="gist_earth",
    opacity=0.6,
    visible=False,  # toggle on from the layer list when inspecting distances
)

viewer.add_labels(
    mask.xarray_data.astype(np.int32),
    name="mask",
    opacity=0.45,
)

viewer.add_labels(
    three_class_map.astype(np.int32),
    name="three_class_map",
    opacity=0.45,
    visible=False,
)

napari.run()