"""Gaussian prediction heads: Center Head and Parameter Head.

The Center Head predicts per-pixel depth → 3D Gaussian centers.
The Parameter Head predicts remaining Gaussian attributes + densification scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


class LevelSpecificBlock(nn.Module):
    """Level-specific processing: 2 convolutional layers per scale level."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim, in_dim, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_dim)
        self.conv2 = nn.Conv2d(in_dim, out_dim, 1)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.act(self.bn1(self.conv1(x)))
        return self.conv2(x)


class GaussianCenterHead(nn.Module):
    """Predict 3D Gaussian centers at multiple scales.

    For each level, predicts a depth map which is then unprojected to 3D
    using the predicted camera parameters.
    """

    def __init__(
        self,
        decoder_dim: int = 256,
        num_levels: int = 3,
    ):
        super().__init__()
        self.num_levels = num_levels

        # Level-specific layers for depth prediction
        self.level_blocks = nn.ModuleList([
            LevelSpecificBlock(decoder_dim, 1)  # Output: 1 channel (depth)
            for _ in range(num_levels)
        ])

    def forward(
        self,
        multi_scale_features: list[Tensor],
    ) -> list[Tensor]:
        """
        Args:
            multi_scale_features: list of L feature maps, coarsest to finest.
                Each: (B * N_ctx, decoder_dim, H_l, W_l).
        Returns:
            depth_maps: list of L depth maps.
                Each: (B * N_ctx, 1, H_l, W_l), positive depths.
        """
        depth_maps = []
        for l, (feat, block) in enumerate(
            zip(multi_scale_features, self.level_blocks)
        ):
            depth = block(feat)
            depth = F.softplus(depth)  # Ensure positive depth
            depth_maps.append(depth)
        return depth_maps


class GaussianParamHead(nn.Module):
    """Predict Gaussian parameters and densification scores at multiple scales.

    Outputs per Gaussian:
        - opacity: 1 (sigmoid activated)
        - rotation: 4 (quaternion, normalized)
        - scale: 3 (log-scale, exp activated)
        - color: 3 or more (SH coefficients)
        - densification score: 1 (for levels 1..L-1)

    Uses RGB shortcut: input RGB is added as residual to predicted color.
    """

    def __init__(
        self,
        decoder_dim: int = 256,
        num_levels: int = 3,
        sh_degree: int = 1,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.sh_degree = sh_degree
        self.sh_coeffs = 3 * (sh_degree + 1) ** 2

        # Parameter dimensions: opacity(1) + rotation(4) + scale(3) + SH(sh_coeffs)
        self.param_dim = 1 + 4 + 3 + self.sh_coeffs

        # RGB shortcut projection
        self.rgb_proj = nn.Conv2d(3, decoder_dim, 1)

        # Level-specific parameter prediction blocks
        self.param_blocks = nn.ModuleList([
            LevelSpecificBlock(decoder_dim, self.param_dim)
            for _ in range(num_levels)
        ])

        # Level-specific densification score blocks (for levels 0..L-2)
        # Level L-1 (finest) does not need densification score since it's the finest
        self.score_blocks = nn.ModuleList([
            LevelSpecificBlock(decoder_dim, 1)
            for _ in range(num_levels - 1)
        ])

    def forward(
        self,
        multi_scale_features: list[Tensor],
        images: Tensor,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """
        Args:
            multi_scale_features: list of L feature maps, coarsest to finest.
                Each: (B * N_ctx, decoder_dim, H_l, W_l).
            images: (B * N_ctx, 3, H, W) input RGB images.
        Returns:
            param_maps: list of L Gaussian parameter maps.
                Each: (B * N_ctx, param_dim, H_l, W_l).
            score_maps: list of (L-1) densification score maps.
                Each: (B * N_ctx, 1, H_l, W_l).
        """
        param_maps = []
        score_maps = []

        for l in range(self.num_levels):
            feat = multi_scale_features[l]
            H_l, W_l = feat.shape[-2:]

            # RGB shortcut: resize RGB to match level resolution and add to features
            rgb_resized = F.interpolate(
                images, size=(H_l, W_l), mode="bilinear", align_corners=False
            )
            rgb_feat = self.rgb_proj(rgb_resized)
            feat_with_rgb = feat + rgb_feat

            # Predict Gaussian parameters (RGB residual applied separately in parse_params)
            params = self.param_blocks[l](feat_with_rgb)
            param_maps.append(params)

            # Predict densification score (not for finest level)
            # Use raw features (without RGB shortcut) for scores
            if l < self.num_levels - 1:
                score = self.score_blocks[l](feat)
                score_maps.append(score)

        return param_maps, score_maps

    def parse_params(
        self, param_map: Tensor, rgb: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Parse raw parameter map into individual Gaussian attributes.

        Args:
            param_map: (B, param_dim, H, W) raw predicted parameters.
            rgb: optional (B, 3, H, W) RGB for shortcut residual.
        Returns:
            dict with 'opacity', 'rotation', 'scale', 'sh' tensors.
        """
        idx = 0

        # Opacity: sigmoid
        opacity = torch.sigmoid(param_map[:, idx:idx + 1])
        idx += 1

        # Rotation: quaternion (w, x, y, z), normalized
        rotation = param_map[:, idx:idx + 4]
        rotation = F.normalize(rotation, p=2, dim=1)
        idx += 4

        # Scale: exp of predicted log-scale
        scale = torch.exp(param_map[:, idx:idx + 3].clamp(max=5.0))
        idx += 3

        # SH / Color
        sh = param_map[:, idx:idx + self.sh_coeffs]
        idx += self.sh_coeffs

        # RGB shortcut for DC component (first 3 SH coefficients)
        if rgb is not None:
            H, W = sh.shape[-2:]
            rgb_resized = F.interpolate(
                rgb, size=(H, W), mode="bilinear", align_corners=False
            )
            sh = sh.clone()
            sh[:, :3] = sh[:, :3] + rgb_resized

        return {
            "opacity": opacity,
            "rotation": rotation,
            "scale": scale,
            "sh": sh,
        }
