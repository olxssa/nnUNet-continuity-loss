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


class DynamicSnakeConv3d(nn.Module):
    """Factorized deformable convolution sampling learned, axis-aligned snake paths."""

    def __init__(self, channels: int, kernel_size: int = 3, max_offset: float = 2.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.max_offset = max_offset
        self.offsets = nn.Conv3d(channels, 3 * kernel_size, kernel_size=1)
        self.projection = nn.Conv3d(channels * 3 * kernel_size, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, depth, height, width = x.shape
        spatial_shape = (depth, height, width)
        offsets = torch.tanh(self.offsets(x)).view(batch, 3, self.kernel_size, depth, height, width)
        offsets = offsets * self.max_offset

        z, y, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, depth, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        base_grid = torch.stack((x_grid, y, z), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1, -1)
        center = self.kernel_size // 2
        sampled = []

        for axis in range(3):
            axis_positions = [
                torch.zeros_like(offsets[:, axis, center]) for _ in range(self.kernel_size)
            ]
            running = axis_positions[center]
            for index in range(center + 1, self.kernel_size):
                running = running + offsets[:, axis, index]
                axis_positions[index] = running
            running = torch.zeros_like(axis_positions[center])
            for index in range(center - 1, -1, -1):
                running = running - offsets[:, axis, index + 1]
                axis_positions[index] = running

            coordinate = 2 - axis
            scale = 2.0 / max(spatial_shape[axis] - 1, 1)
            for index, deformation in enumerate(axis_positions):
                grid = base_grid.clone()
                displacement = (index - center + deformation) * scale
                grid[..., coordinate] += displacement
                sampled.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))

        return self.projection(torch.cat(sampled, dim=1))


class AxialSelfAttention(nn.Module):
    """Apply 1D self-attention along each spatial axis, one axis at a time."""

    def __init__(self, channels: int, spatial_dims: int, num_heads: int) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"Attention channels ({channels}) must be divisible by heads ({num_heads}).")
        self.spatial_dims = spatial_dims
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for axis in range(self.spatial_dims):
            spatial = list(range(self.spatial_dims))
            order = [0] + [dim + 1 for dim in spatial if dim != axis] + [axis + 1, x.ndim - 1]
            inverse_order = [order.index(dim) for dim in range(x.ndim)]
            channel_last = x.movedim(1, -1).permute(order)
            sequence_length = channel_last.shape[-2]
            channels = channel_last.shape[-1]
            sequence = channel_last.reshape(-1, sequence_length, channels)
            normalized = self.norm(sequence)
            attended = self.attention(normalized, normalized, normalized, need_weights=False)[0]
            channel_last = (sequence + attended).reshape(channel_last.shape)
            x = channel_last.permute(inverse_order).movedim(-1, 1)
        return x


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
        use_snake_conv: bool = False,
        use_self_attention: bool = False,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if len(features) < 2:
            raise ValueError("`features` must contain at least 2 encoder stages.")
        if use_snake_conv and spatial_dims != 3:
            raise ValueError("Dynamic snake convolution is currently implemented for 3D only.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.spatial_dims = spatial_dims
        self.features = list(features)
        self.deep_supervision = deep_supervision
        self.use_snake_conv = use_snake_conv
        self.use_self_attention = use_self_attention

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

        self.snake_conv = DynamicSnakeConv3d(self.features[-1]) if use_snake_conv else nn.Identity()
        self.self_attention = (
            AxialSelfAttention(self.features[-1], spatial_dims, attention_heads)
            if use_self_attention
            else nn.Identity()
        )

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
            else:
                out = self.self_attention(self.snake_conv(out))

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