from typing import List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_op(spatial_dims: int):
    if spatial_dims == 2:
        return nn.Conv2d
    if spatial_dims == 3:
        return nn.Conv3d
    raise ValueError(f"Unsupported spatial_dims={spatial_dims}; expected 2 or 3.")


def _norm_op(spatial_dims: int):
    if spatial_dims == 2:
        return nn.InstanceNorm2d
    if spatial_dims == 3:
        return nn.InstanceNorm3d
    raise ValueError(f"Unsupported spatial_dims={spatial_dims}; expected 2 or 3.")


def _pool_op(spatial_dims: int):
    if spatial_dims == 2:
        return nn.MaxPool2d
    if spatial_dims == 3:
        return nn.MaxPool3d
    raise ValueError(f"Unsupported spatial_dims={spatial_dims}; expected 2 or 3.")


def _transpose_conv_op(spatial_dims: int):
    if spatial_dims == 2:
        return nn.ConvTranspose2d
    if spatial_dims == 3:
        return nn.ConvTranspose3d
    raise ValueError(f"Unsupported spatial_dims={spatial_dims}; expected 2 or 3.")


class ConvBlock(nn.Module):
    """Two conv-norm-leakyrelu layers used across nnU-Net stages."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        Conv = _conv_op(spatial_dims)
        Norm = _norm_op(spatial_dims)

        layers: List[nn.Module] = [
            Conv(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            Norm(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout(p=dropout_p))
        layers.extend(
            [
                Conv(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                Norm(out_channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class nnUNetContinuity(nn.Module):
    """
    2D/3D nnU-Net backbone with deep supervision heads.
    When `deep_supervision=True`, `forward` returns `(main_logits, aux_logits_list)`
    ordered from highest resolution (aux[0] == main_logits) to coarser decoder stages.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        spatial_dims: int = 3,
        features: Sequence[int] = (32, 64, 128, 256, 320),
        deep_supervision: bool = True,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        if len(features) < 2:
            raise ValueError("`features` must contain at least 2 encoder stages.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.spatial_dims = spatial_dims
        self.features = list(features)
        self.deep_supervision = deep_supervision

        Pool = _pool_op(spatial_dims)
        UpConv = _transpose_conv_op(spatial_dims)
        HeadConv = _conv_op(spatial_dims)

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        ch_in = in_channels
        for idx, ch_out in enumerate(self.features):
            self.encoders.append(ConvBlock(spatial_dims, ch_in, ch_out, dropout_p=dropout_p))
            if idx < len(self.features) - 1:
                self.pools.append(Pool(kernel_size=2, stride=2))
            ch_in = ch_out

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for idx in range(len(self.features) - 2, -1, -1):
            skip_ch = self.features[idx]
            up_in_ch = self.features[idx + 1]
            self.upconvs.append(UpConv(up_in_ch, skip_ch, kernel_size=2, stride=2, bias=False))
            self.decoders.append(
                ConvBlock(spatial_dims, skip_ch * 2, skip_ch, dropout_p=dropout_p)
            )

        # Decoder outputs are ordered from deepest/coarsest to shallowest/finest
        self.seg_heads = nn.ModuleList(
            [HeadConv(ch, num_classes, kernel_size=1) for ch in reversed(self.features[:-1])]
        )

    def forward(self, x: torch.Tensor):
        skips: List[torch.Tensor] = []
        out = x
        for idx, enc in enumerate(self.encoders):
            out = enc(out)
            if idx < len(self.pools):
                skips.append(out)
                out = self.pools[idx](out)

        decoder_feats: List[torch.Tensor] = []
        for idx, (up, dec) in enumerate(zip(self.upconvs, self.decoders)):
            skip = skips[len(skips) - 1 - idx]
            out = up(out)
            if out.shape[2:] != skip.shape[2:]:
                mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                out = F.interpolate(out, size=skip.shape[2:], mode=mode, align_corners=False)
            out = torch.cat([skip, out], dim=1)
            out = dec(out)
            decoder_feats.append(out)

        # decoder_feats[-1] is full resolution
        logits_per_stage = [
            head(feat) for head, feat in zip(self.seg_heads, decoder_feats)
        ]
        # Reverse so index 0 is full resolution
        logits_per_stage = list(reversed(logits_per_stage))

        if self.deep_supervision and self.training:
            return logits_per_stage[0], logits_per_stage
        return logits_per_stage[0]