import xarray as xr

from arkitekt import connect
from mikro import Mikro
from mikro.api.schema import (
    AnnotationKind,
    ArrayDatasetFilter,
    DerivedPick,
    SegmentationKind,
)

from pathlib import Path

def load_pairs(
    mikro: Mikro, folder_id: str = "2", level: int = 0
    ) -> tuple[list[xr.DataArray], list[xr.DataArray]]:
    images, masks = [], []
    pairs = mikro.derived_pairs(
        # Derived paris searches the lineage tree so we need to say where it starts,
        # here we say every array dataset in tiagos folder ID, of course this could be
        # cooler if we said "all array datasets measuring AISES" (my knowledge graph idea <3 lol)
        sources=ArrayDatasetFilter(not_derived=True, folder=folder_id), # folder ID found by right-click on folder -> Debug describe -> Id
        # No WE say which steps we want to filter, by so here all create array datasets from
        # the initial filer are fine:
        steps=[
            ArrayDatasetFilter(
                segmentation=SegmentationKind.INSTANCE,  # it needs to be a an instance label map (not a semantic label map)
                labelled_by=AnnotationKind.PATH,  # we could also leave this out
            )
        ],
        # AS this could potential be multiple pairs (like imaging we ran the segmentation multiple times)
        # we can say which one we want to keep, the latest, the earliest or all of them. (so we ould have A-B, A-C, A-D)
        # ONLY will fail the query if there is more than one pair, so we can be sure we only have one pair.
        # (LATEST / EARLIEST keep one, ALL keeps every map).
        pick=DerivedPick.ONLY,
    )
    for pair in pairs:
        # The lens the map was computed from: the AIS channel, not the whole image.
        image = pair.source
        image_dataset = mikro.get_array_dataset(image.id)
        image_array = image_dataset.to_xarray(level=int(level))
        mask_array = pair.derived.to_xarray(level=int(level))
        images.append(image_array)
        masks.append(mask_array)
        src_gb = image_array.nbytes / 1_000_000_000
        drv_gb = mask_array.nbytes / 1_000_000_000
        print(
            f"  {pair.source.id} '{pair.source.name}' → {pair.derived.id}: "
            f"{dict(images[-1].sizes)} ({src_gb:.2f} GB, {drv_gb:.2f} GB)"
        )
    return images, masks


if __name__ == "__main__":
    with connect(Mikro, reauth=False) as mikro:
        images, masks = load_pairs(mikro, folder_id="2", level=0)
    print(f"{len(images)} pairs found")