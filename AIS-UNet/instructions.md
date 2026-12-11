# 3D AIS instance segmentation (simple implementation)

This example trains a 3D nnU-Net-style encoder/decoder from integer instance masks. The network predicts three semantic classes: background, AIS interior, and contact boundary. It does **not** assign a permanent class to each of the AIS instances. At inference, [`instances_from_prediction`](./preprocessing.py) uses the foreground distance transform and predicted contact boundaries as watershed markers/barriers to produce instance IDs.

## Input data

Each image/mask pair must cover the same voxels, in the same orientation and voxel spacing. Masks must be integer instance-label volumes: zero is background and each AIS has a distinct positive ID. Supported input formats are TIFF, NIfTI, NumPy `.npy`, and `.npz` (the first stored array is used for `.npz`). A 3D image is one channel; 4D images are interpreted as channel-first.

Create CSV manifests with `image,mask` columns. Paths can be absolute or relative to the manifest:

```csv
image,mask
data/images/case_001.tif,data/instances/case_001.tif
data/images/case_002.tif,data/instances/case_002.tif
```

Keep complete images, not patches from the same image, in only one of the train/validation splits.

### Download pairs from Arkitekt

Enter the `AIS-UNet` directory, install the project dependencies, and create
the local output directory:

```bash
cd AIS-UNet
uv sync
mkdir -p data
```

Arkitekt/Mikro authentication must already be configured. By default, the
downloader uses the Arkitekt identifier `olyssa`; use `--identifier` to provide
a different identifier if needed.

By default, the downloader discovers derived 3D instance-mask pairs in Arkitekt folder ID `2`,
using the AIS lens for the source image, and automatically creates train/validation assignments:

```bash
uv run python download_arkitekt_data.py \
  --output-dir data
```

Use `--folder-id` to change the source folder, `--val-fraction` to change the validation proportion
(default `0.2`), and `--seed` to control deterministic split assignment. The generated assignments
are written to `data/arkitekt_pairs.csv`.

For example:

```bash
uv run python download_arkitekt_data.py \
  --folder-id 2 \
  --val-fraction 0.20 \
  --seed 42 \
  --output-dir data
```

You can also provide an existing CSV assigning every Arkitekt image/mask ID pair to `train` or `val`:

```csv
image_id,mask_id,split
1,670,train
2,671,val
```

Create `data/arkitekt_pairs.csv` with at least one pair assigned to each split,
then run the downloader while inside `AIS-UNet`:

```bash
mkdir -p data

uv run python download_arkitekt_data.py \
  --pairs-csv data/arkitekt_pairs.csv \
  --identifier olyssa \
  --output-dir data
```

The script saves images as TIFFs in `data/images/`, instance masks in `data/instances/`, and writes `data/train.csv` and `data/val.csv` with paths relative to `data`. Assign at least one pair to each split before training. Existing output files are not overwritten unless `--overwrite` is passed.

You may omit `--output-dir` to use `data`, which is now the script default:

```bash
uv run python download_arkitekt_data.py
```

Verify the downloaded files and manifests:

```bash
head -n 10 data/train.csv
head -n 10 data/val.csv
wc -l data/train.csv data/val.csv
find data/images data/instances -maxdepth 1 -type f | sort
```

### Troubleshooting missing Arkitekt datasets

Automatic discovery uses `pair.source.id` for the source image ID and
`pair.derived.id` for the instance-mask ID, matching `get_3d_masks.py`. Do not
replace these with `pair.source_lens.id`: the lens ID can differ from the source
dataset ID.

If downloading reports an error such as:

```text
GraphQLException: ArrayDataset matching query does not exist.
```

the discovered image or mask ID does not exist, is no longer available, or is
not accessible to the authenticated account. Arkitekt pair discovery may return
stale derived pairs.

The downloader now forces reauthentication and skips unavailable or invalid
pairs, continuing with the remaining data. It also requires at least one
downloaded pair in both `train` and `val`.

After reauthentication, rerun discovery:

```bash
uv run python download_arkitekt_data.py \
  --output-dir data \
  --overwrite
```

To test a specific pair, provide an existing pair in
`data/arkitekt_pairs.csv` and rerun with `--pairs-csv`.

## Preprocessing and training behavior

For each image channel, the data loader:

1. Clips intensities to the configured per-volume percentiles (default 0.5 and 99.5).
2. Optionally applies 3D Gaussian smoothing (`--gaussian-sigma`) and CLAHE contrast enhancement (`--contrast clahe`).
3. Z-normalizes the resulting channel to zero mean and unit standard deviation.
4. Pads volumes smaller than the patch and takes random training crops; 70% of training crops are centered on a foreground voxel by default. Validation uses a center crop.

The mask preprocessing retains the instance IDs to find voxel contacts, then creates a 3-class target. The interface between touching instance IDs is labeled as boundary class 2 (optionally dilated by `--boundary-width`); the remaining instance voxels are class 1. No boundary is invented between separated AIS.

Training uses AdamW and the selected nnU-Net continuity-loss compound objective. Deep supervision applies geometrically decreasing weights to decoder outputs and resizes categorical masks with nearest-neighbor interpolation. The default objective is `DC_and_clDC_and_CE_loss`. The BCE variants receive one-hot targets. Topology variants use the repository's persistent-homology loss and may be considerably slower.

The optional `--snake-conv` adds dynamic snake sampling at the 3D bottleneck. `--self-attention` adds 1D axial attention along each spatial axis at the bottleneck. Both are off by default.

After each epoch, validation reports aggregate foreground Dice, sensitivity (recall), specificity, precision, recall, 3D clDice, largest-connected-component ratio, and the number of predicted foreground components across center-cropped patches. Sensitivity and recall are both calculated from the aggregate TP, FN, and FP counts and are therefore identical. These metrics remain patch/voxel-level semantic metrics; they do not report instance-aware AP or panoptic quality. Use instance AP, panoptic quality, or per-object matching for model selection if instance separation is the key endpoint.

## Train

These instructions target an Apple Silicon MacBook using the PyTorch MPS GPU backend. Run setup and training in macOS with Python 3.14 available. `--device mps` is now the default.

Install this repository and its dependencies in the active environment. If you use any topology loss, the current compound-loss module imports `torch_topological` at module load time and persistent-homology losses are not supported by MPS. For the recommended MPS-compatible clDice training, topology installation is not required. Run from inside `AIS-UNet`:

```bash
uv sync
```

```bash
uv run python train.py \
  --spatial-dims 3 \
  --patch-size 64 64 64 \
  --batch-size 2 \
  --num-workers 2 \
  --epochs 50 \
  --train-manifest data/train.csv \
  --val-manifest data/val.csv \
  --loss DC_and_clDC_and_CE_loss \
  --device mps \
  --save-dir checkpoints
```

Choose any supported loss with `--loss`: `DC_and_CE_loss`, `DC_and_BCE_loss`, `DC_and_clDC_and_CE_loss`, `DC_and_clDC_and_BCE_loss`, `DC_and_BCE_and_topo_loss`, or `DC_and_CE_and_topo_loss`. For example, try the simpler `DC_and_CE_loss` baseline before adding clDice or topology terms. The model requires exactly three classes because the preprocessing target encodes background, interior, and contact boundary.

MPS training runs in float32 because mixed precision is disabled. The `--snake-conv` and `--self-attention` options can use MPS fallback for operations that the MPS backend does not implement. Persistent-homology topology losses are not supported for MPS; use a Dice/CE or Dice/clDice/CE objective instead.

Enable the optional modules with `--snake-conv` and/or `--self-attention`; use `--attention-heads` to change the attention head count. Optional preprocessing examples:

```bash
--clip-percentiles 1 99 --gaussian-sigma 0.5 --contrast clahe --boundary-width 2
```

## Pause and resume

`--pause-file checkpoints/PAUSE` makes training finish its current epoch, save `latest_model.pt`, and wait while that file exists. Remove the file to resume in the same process. To stop the process and resume later, use the saved checkpoint:

```bash
uv run python -m AIS-UNet.train ... --device mps --resume checkpoints/latest_model.pt
```

`latest_model.pt` is written after every epoch; `best_model.pt` is selected by validation foreground Dice.

## Turning semantic predictions into instances

For a predicted 3-class map (0 background, 1 interior, 2 contact boundary), call:

```python
from AIS-UNet.preprocessing import instances_from_prediction

instance_ids = instances_from_prediction(class_map, spacing=(z_spacing, y_spacing, x_spacing))
```

The decoder computes a 3D Euclidean distance transform, treats connected predicted interior regions as watershed markers, and raises the watershed surface at predicted contact boundaries. `minimum_size` can filter tiny fragments. Inspect overlays and tune the boundary width, patch size, and watershed behavior on held-out volumes. Distance-transform watershed is a practical baseline, not a guarantee: if intertwined AIS have no visible boundary in the image and no consistent annotation cue, a semantic U-Net cannot infer which object owns those voxels. In that case, consider an explicit embedding/centerline or instance-distance regression head and evaluate against instance-level metrics; those are not trained by this example.
