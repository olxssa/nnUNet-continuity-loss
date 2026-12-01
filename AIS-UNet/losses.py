from typing import List, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from nnunetv2.training.loss.compound_losses import (
    DC_and_BCE_and_topo_loss,
    DC_and_BCE_loss,
    DC_and_CE_and_topo_loss,
    DC_and_CE_loss,
    DC_and_clDC_and_BCE_loss,
    DC_and_clDC_and_CE_loss,
)
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


LOSS_CHOICES = (
    "DC_and_CE_loss",
    "DC_and_BCE_loss",
    "DC_and_clDC_and_CE_loss",
    "DC_and_clDC_and_BCE_loss",
    "DC_and_BCE_and_topo_loss",
    "DC_and_CE_and_topo_loss",
)


def build_training_loss(
    loss_name: str,
    num_classes: int,
    topology_weight: float = 1.0,
    deep_supervision_stages: int = 4,
) -> nn.Module:
    """Build the selected nnUNet-continuity-loss objective and deep-supervision wrapper."""
    if loss_name not in LOSS_CHOICES:
        raise ValueError(f"Unknown loss {loss_name!r}; choose from {', '.join(LOSS_CHOICES)}.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if deep_supervision_stages < 1:
        raise ValueError("deep_supervision_stages must be positive.")
    if topology_weight < 0:
        raise ValueError("topology_weight must be non-negative.")

    soft_dice_kwargs = {"batch_dice": False, "smooth": 1e-5, "do_bg": False, "ddp": False}
    cl_dice_kwargs = {"batch_dice": False, "simplify_diff": False, "do_bg": False, "ddp": False}

    if loss_name == "DC_and_CE_loss":
        base_loss = DC_and_CE_loss(soft_dice_kwargs, {}, ignore_label=None)
    elif loss_name == "DC_and_BCE_loss":
        base_loss = DC_and_BCE_loss({}, {**soft_dice_kwargs, "do_bg": True}, use_ignore_label=False)
    elif loss_name == "DC_and_clDC_and_CE_loss":
        base_loss = DC_and_clDC_and_CE_loss(
            soft_dice_kwargs, cl_dice_kwargs, {}, weight_ce=2 / 3, weight_dice=2 / 3, weight_cldice=2
        )
    elif loss_name == "DC_and_clDC_and_BCE_loss":
        base_loss = DC_and_clDC_and_BCE_loss(
            {**soft_dice_kwargs, "do_bg": True},
            cl_dice_kwargs,
            {},
            weight_ce=2 / 3,
            weight_dice=2 / 3,
            weight_cldice=2,
        )
    elif loss_name == "DC_and_BCE_and_topo_loss":
        base_loss = DC_and_BCE_and_topo_loss(
            {}, {**soft_dice_kwargs, "do_bg": True}, weight_topo=topology_weight
        )
    else:
        base_loss = DC_and_CE_and_topo_loss(
            soft_dice_kwargs, {}, weight_topo=topology_weight
        )

    weights = [1 / (2**stage) for stage in range(deep_supervision_stages)]
    weight_sum = sum(weights)
    return DeepSupervisionWrapper(base_loss, [weight / weight_sum for weight in weights])


def targets_for_deep_supervision(
    target: torch.Tensor,
    outputs: Sequence[torch.Tensor],
    num_classes: int,
    loss_name: str,
) -> list[torch.Tensor]:
    """Resize labels to each output and one-hot encode them for BCE objectives."""
    if target.ndim != outputs[0].ndim or target.shape[1] != 1:
        raise ValueError(f"Expected target shape (B, 1, *spatial), got {tuple(target.shape)}")

    target_pyramid = []
    for output in outputs:
        stage_target = target
        if stage_target.shape[2:] != output.shape[2:]:
            stage_target = F.interpolate(stage_target.float(), size=output.shape[2:], mode="nearest").long()
        if loss_name in {"DC_and_BCE_loss", "DC_and_clDC_and_BCE_loss", "DC_and_BCE_and_topo_loss"}:
            stage_target = F.one_hot(stage_target[:, 0].long(), num_classes=num_classes).movedim(-1, 1).float()
        target_pyramid.append(stage_target)
    return target_pyramid


def _max_pool(x: torch.Tensor, spatial_dims: int, kernel_size: int = 3) -> torch.Tensor:
    padding = kernel_size // 2
    if spatial_dims == 2:
        return F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    if spatial_dims == 3:
        return F.max_pool3d(x, kernel_size=kernel_size, stride=1, padding=padding)
    raise ValueError(f"Unsupported spatial_dims={spatial_dims}")


def _min_pool(x: torch.Tensor, spatial_dims: int, kernel_size: int = 3) -> torch.Tensor:
    return -_max_pool(-x, spatial_dims=spatial_dims, kernel_size=kernel_size)


def soft_skeletonize(
    prob: torch.Tensor,
    spatial_dims: int,
    num_iter: int = 10,
) -> torch.Tensor:
    """
    Iterative morphological soft-skeletonization for foreground probabilities
    with shape (B, C_fg, *spatial_shape) and values in [0, 1].
    """
    img = prob
    skel = F.relu(img - _max_pool(_min_pool(img, spatial_dims), spatial_dims))
    for _ in range(num_iter):
        img = _min_pool(img, spatial_dims)
        opened = _max_pool(_min_pool(img, spatial_dims), spatial_dims)
        delta = F.relu(img - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftDiceCELoss(nn.Module):
    """Combined Soft Dice + Cross-Entropy loss for multi-class or binary segmentation."""

    def __init__(
        self,
        num_classes: int,
        smooth: float = 1e-5,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        include_background: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.include_background = include_background
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets expected as integer class indices (B, *spatial_shape)
        targets_long = targets.long()
        ce_loss = self.ce(logits, targets_long)

        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets_long, num_classes=self.num_classes)
        # Move class dim from last to index 1
        perm = [0, one_hot.ndim - 1] + list(range(1, one_hot.ndim - 1))
        one_hot = one_hot.permute(*perm).float()

        start_c = 0 if self.include_background else 1
        probs_fg = probs[:, start_c:]
        targets_fg = one_hot[:, start_c:]

        reduce_dims = tuple(range(2, probs_fg.ndim))
        intersection = (probs_fg * targets_fg).sum(dim=reduce_dims)
        denom = probs_fg.sum(dim=reduce_dims) + targets_fg.sum(dim=reduce_dims)
        dice_score = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.dice_weight * dice_loss + self.ce_weight * ce_loss


class ContinuitySkeletonLoss(nn.Module):
    """
    Continuity-preserving loss based on soft centerline/skeleton overlap
    (clDice-style precision & sensitivity of skeletons) to penalize broken
    thin or tubular structures.
    """

    def __init__(
        self,
        num_classes: int,
        spatial_dims: int,
        skel_iters: int = 8,
        smooth: float = 1e-5,
        include_background: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.spatial_dims = spatial_dims
        self.skel_iters = skel_iters
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_long = targets.long()
        probs = F.softmax(logits, dim=1)

        one_hot = F.one_hot(targets_long, num_classes=self.num_classes)
        perm = [0, one_hot.ndim - 1] + list(range(1, one_hot.ndim - 1))
        gt_probs = one_hot.permute(*perm).float()

        start_c = 0 if self.include_background else 1
        pred_fg = probs[:, start_c:]
        gt_fg = gt_probs[:, start_c:]

        if pred_fg.numel() == 0 or gt_fg.sum() == 0:
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        skel_pred = soft_skeletonize(pred_fg, self.spatial_dims, num_iter=self.skel_iters)
        skel_gt = soft_skeletonize(gt_fg, self.spatial_dims, num_iter=self.skel_iters)

        reduce_dims = tuple(range(2, pred_fg.ndim))
        tprec = ((skel_pred * gt_fg).sum(dim=reduce_dims) + self.smooth) / (
            skel_pred.sum(dim=reduce_dims) + self.smooth
        )
        tsens = ((skel_gt * pred_fg).sum(dim=reduce_dims) + self.smooth) / (
            skel_gt.sum(dim=reduce_dims) + self.smooth
        )

        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return 1.0 - cl_dice.mean()


class DeepSupervisionContinuityLoss(nn.Module):
    """
    Combines base Dice+CE and ContinuitySkeletonLoss across deep supervision scales.
    """

    def __init__(
        self,
        num_classes: int,
        spatial_dims: int,
        continuity_weight: float = 0.5,
        ds_weights: Optional[Sequence[float]] = None,
        skel_iters: int = 8,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.continuity_weight = continuity_weight
        self.ds_weights = list(ds_weights) if ds_weights is not None else None
        self.base_loss = SoftDiceCELoss(num_classes=num_classes)
        self.cont_loss = ContinuitySkeletonLoss(
            num_classes=num_classes,
            spatial_dims=spatial_dims,
            skel_iters=skel_iters,
        )

    def _stage_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape[2:] != target.shape[1:]:
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            # Interpolate target mask with nearest neighbor
            target = F.interpolate(
                target.unsqueeze(1).float(),
                size=logits.shape[2:],
                mode=mode if False else "nearest",
            ).squeeze(1).long()
        base = self.base_loss(logits, target)
        cont = self.cont_loss(logits, target)
        return base + self.continuity_weight * cont

    def forward(self, preds, target: torch.Tensor) -> torch.Tensor:
        if isinstance(preds, (list, tuple)):
            stages: List[torch.Tensor] = list(preds)
            weights = self.ds_weights
            if weights is None or len(weights) != len(stages):
                raw = [1.0 / (2**i) for i in range(len(stages))]
                s = sum(raw)
                weights = [w / s for w in raw]
            total = torch.tensor(0.0, device=target.device, dtype=stages[0].dtype)
            for w, logits in zip(weights, stages):
                total = total + w * self._stage_loss(logits, target)
            return total
        return self._stage_loss(preds, target)