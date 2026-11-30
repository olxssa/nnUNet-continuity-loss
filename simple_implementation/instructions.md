# Simple Implementation of UNet-Continuity-Loss

## Fixed Parameters
* Learning rate: PolyLR Schedule (Init: 0.01)
* Loss function: Dice + Cross-Entropy + clDice + compound loss + robust ce loss + topo loss?
* additional: Deep supervision + loss scalers

## Data in Manifest File
e.g.: train.csv:

image,mask
/data/arrays/case_001.npy,/data/masks/case_001.nii.gz
/data/arrays/case_002.npy,/data/masks/case_002.nii.gz

## For 3D run via

```
python train.py \
  --device mps \
  --amp-dtype bfloat16 \
  --spatial-dims 3 \
  --in-channels 1 \
  --num-classes 2 \
  --patch-size 64 64 64 \
  --batch-size 2 \
  --num-workers 2 \
  --epochs 50 \
  --train-manifest data/train.csv \
  --val-manifest data/val.csv \
  --save-dir checkpoints
```