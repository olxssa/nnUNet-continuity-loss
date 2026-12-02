from pathlib import Path
import napari
from arkitekt import connect
from mikro import Mikro

mikro = connect(Mikro, identifier="olyssa").enter()
data = mikro.get_array_dataset(12)
data_c1 = data.xarray_data.sel(c=1)

def main(data_c1) -> None:
    viewer = napari.Viewer()
    viewer.add_image(data_c1, name=path.stem)

    # Load the nnInteractive dock widget
    _, widget = viewer.window.add_plugin_dock_widget(
        plugin_name="napari-nninteractive",
        widget_name=None,
    )

    napari.run()


if __name__ == "__main__":
    main(im)