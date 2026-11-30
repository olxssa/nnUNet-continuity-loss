#%%
from arkitekt import connect
from mikro import Mikro
import xarray as xr
import tifffile

#%%
mikro = connect(Mikro, identifier="olyssa").enter()
data = mikro.get_array_dataset(12)
data_c1 = data.xarray_data.sel(c=1)
data_c


# %%
type(data_c1)

# %%


# %%
data.shape
# %%
import matplotlib.pyplot as plt
import xarray as xr

plt.imshow(data.xarray_data.sel(c=1, z=1)) # data.xarray_data.sel(c=1, z=1).compute()
# %%
data

# %%
# Binary megabytes (MiB, standard for memory: 1 MB = 1024 * 1024 bytes)
size_mib = data_c1.nbytes / (1024**2)

# Decimal megabytes (1 MB = 1,000,000 bytes)
size_mb = data_c1.nbytes / 1e6

print(f"Size: {size_mib:.2f} MiB ({size_mb:.2f} MB)")
print(f"Shape: {data_c1.shape}, dtype: {data_c1.dtype}")

# %%
from pathlib import Path


def check_swc_3d(swc_path: str | Path, tol: float = 1e-9) -> bool:
    z_values: list[float] = []

    with open(swc_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            print(raw_line)
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 7:
                raise ValueError(
                    f"Line {line_num} in {swc_path} has fewer than 7 fields: {raw_line!r}"
                )

            z = float(parts[4])
            z_values.append(z)

    if not z_values:
        print("No trace points found in the SWC file.")
        return False

    z_min = min(z_values)
    z_max = max(z_values)
    z_span = z_max - z_min
    is_3d = z_span > tol

    if is_3d:
        print(
            f"Traces stretch into 3D (z span: {z_span:.6g}, range: [{z_min:.6g}, {z_max:.6g}])."
        )
    else:
        print(
            f"Traces are flat in Z / 2D (z span: {z_span:.6g}, z ≈ {z_min:.6g})."
        )

    return is_3d


if __name__ == "__main__":
    check_swc_3d('/Users/olyssa/Downloads/dataset/Labels- tracing/10.swc')