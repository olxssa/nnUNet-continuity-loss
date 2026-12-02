# 3D AIS instance segmentation (simple implementation)

This example trains a 3D nnU-Net-style encoder/decoder from integer instance masks. The network predicts three semantic classes: background, AIS interior, and contact boundary. It does **not** assign a permanent class to each of the AIS instances. At inference, [`instances_from_prediction`](./preprocessing.py) uses the foreground distance transform and predicted contact boundaries as watershed markers/barriers to produce instance IDs.

## Input data

Each image/mask pair must cover the same voxels, in the same orientation and voxel spacing. Masks must be integer instance-label volumes: zero is background and each AIS has a distinct positive ID. Supported input formats are TIFF, NIfTI, NumPy `.npy`, and `.npz` (the first stored array is used for `.npz`). A 3D image is one channel; 4D images are interpreted as channel-first.

Create CSV manifests with `image,mask` columns. Paths can be absolute or relative to the manifest:

```csv
image,mask
/data/images/case_001.tif,/data/instances/case_001.tif
/data/images/case_002.tif,/data/instances/case_002.tif
```

Keep complete images, not patches from the same image, in only one of the train/validation splits.

### Download pairs from Arkitekt

Create a CSV assigning every Arkitekt image/mask ID pair to either `train` or `val`:

```csv
image_id,mask_id,split
1,670,train
```

Make output directory and run the downloader from the repository root (Arkitekt/Mikro authentication must already be configured):

```bash
python AIS-UNet/download_arkitekt_data.py \
  --pairs-csv data/arkitekt_pairs.csv \
  --output-dir /data
```

The script saves images as TIFFs in `/data/images/`, instance masks in `/data/instances/`, and writes `/data/train.csv` and `/data/val.csv` with paths relative to `/data`. Assign at least one pair to each split before training. Existing output files are not overwritten unless `--overwrite` is passed.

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

Install this repository and its dependencies in the active environment. If you use any topology loss, the current compound-loss module imports `torch_topological` at module load time and persistent-homology losses are not supported by MPS. For the recommended MPS-compatible clDice training, topology installation is not required. Then run from the repository root:

```bash
uv sync
```

```bash
uv run python -m AIS-UNet.train \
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
