"""Print a dataset's pyramid levels and level 0 as xarray, physical coordinates and anchors included.

python read_dataset_xarray.py [dataset_id] [level]
"""

import sys

from arkitekt import App, connect
from mikro import Mikro

ANCHORS = [
    "acquisition_window.start",
    "channel_label.label",
    "microscope.stage.z",
    "microscope.elements[laser-diode-405-405-nm].engaged",
    "microscope.elements[laser-wll-590-nm].engaged",
    "microscope.elements[detector-*].gain",
    "microscope.beams[detector].wavelength",
    "labelling.fluorophore",
]

def main(dataset_id: str = "55", level: str = "0") -> None:
    with connect(App("testing-dev", clients=[Mikro]), reauth=False) as rt:
        mikro = rt.require(Mikro)
        dataset = mikro.get_array_dataset(dataset_id)
        print(
            f"{dataset.id} '{dataset.name}' {list(dataset.axis_names)} {list(dataset.shape)}"
        )
        for scale in dataset.scales():
            print(f"  level {scale.level}: {list(scale.shape)}")
        print(dataset.to_xarray(level=int(level), anchors=ANCHORS))


if __name__ == "__main__":
    main(*sys.argv[1:3])