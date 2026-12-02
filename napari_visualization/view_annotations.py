import napari

from arkitekt import connect
from mikro import Mikro
import xarray as xr
import tifffile

mikro = connect(Mikro, identifier="olyssa").enter()
data = mikro.get_array_dataset(670)

# If `xarray_data` is a method, call it; if it's a property, remove the parentheses
xr_obj = data.xarray_data() if callable(data.xarray_data) else data.xarray_data

# If `xr_obj` is an xarray.Dataset, pick your mask variable; if already a DataArray, use it directly
if hasattr(xr_obj, "data_vars"):
    print("Variables:", list(xr_obj.data_vars))
    mask_da = xr_obj[list(xr_obj.data_vars)[0]]
else:
    mask_da = xr_obj

mask_dask = mask_da.data.rechunk((12, 256, 256))

viewer = napari.Viewer()
labels_layer = viewer.add_labels(
    mask_dask,
    name=getattr(mask_da, "name", None) or "3D Mask",
    opacity=0.6,
)
viewer.dims.ndisplay = 3
labels_layer.rendering = "translucent"

napari.run()