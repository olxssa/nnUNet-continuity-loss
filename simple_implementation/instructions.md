# Simple Implementation of UNet-Continuity-Loss

## Fixed Parameters
* Learning rate: PolyLR Schedule (Init: 0.01)
* Loss function: Dice + Cross-Entropy + clDice + compound loss + robust ce loss + topo loss?
* additional: Deep supervision + loss scalers


## Run via

```
python train.py --spatial-dims 3 --epochs 5 --batch-size 2 --continuity-weight 0.5
```