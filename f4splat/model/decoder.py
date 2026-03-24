"""Modified DPT-based decoder for multi-scale Gaussian prediction.

Produces multi-resolution feature maps at L levels from backbone image tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


class ConvBlock(nn.Module):
    """Conv-BN-GELU block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualConvBlock(nn.Module):
    """Residual block with two convolutions."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + residual)


class ReassembleBlock(nn.Module):
    """Project backbone tokens to spatial feature maps at a given resolution."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.post_conv = ConvBlock(out_dim, out_dim)

    def forward(self, tokens: Tensor, H: int, W: int) -> Tensor:
        """
        Args:
            tokens: (B, N_patches, C) image tokens.
            H, W: spatial dimensions of patch grid.
        Returns:
            features: (B, out_dim, H, W).
        """
        x = self.proj(tokens)  # (B, H*W, out_dim)
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        return self.post_conv(x)


class FusionBlock(nn.Module):
    """DPT fusion block: residual convs + upsample to target size."""

    def __init__(self, dim: int):
        super().__init__()
        self.res1 = ResidualConvBlock(dim)
        self.res2 = ResidualConvBlock(dim)

    def forward(
        self, x: Tensor, target_h: int, target_w: int, skip: Tensor | None = None
    ) -> Tensor:
        """
        Args:
            x: (B, C, H, W) input feature map.
            target_h, target_w: target spatial resolution.
            skip: optional (B, C, H', W') skip connection (interpolated to match x).
        Returns:
            (B, C, target_h, target_w) fused features.
        """
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(
                    skip, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            x = x + skip
        x = self.res1(x)
        x = self.res2(x)
        if x.shape[-2] != target_h or x.shape[-1] != target_w:
            x = F.interpolate(
                x, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        return x


class DPTDecoder(nn.Module):
    """Modified DPT decoder for multi-scale feature extraction.

    Takes backbone image tokens and produces feature maps at L levels with
    increasing spatial resolution (coarsest to finest).

    For L=3 with input H x W:
        Level 0 (coarsest): H/4 x W/4
        Level 1 (mid):      H/2 x W/2
        Level 2 (finest):   H   x W
    """

    def __init__(
        self,
        backbone_dim: int = 1024,
        decoder_dim: int = 256,
        num_levels: int = 3,
        patch_size: int = 14,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.decoder_dim = decoder_dim
        self.patch_size = patch_size

        # Reassemble: project backbone tokens to decoder feature maps
        self.reassemble = ReassembleBlock(backbone_dim, decoder_dim)

        # Fusion blocks: one per level, each takes features and outputs at target resolution
        self.fusion_blocks = nn.ModuleList([
            FusionBlock(decoder_dim) for _ in range(num_levels)
        ])

        # Initial conv after reassembly
        self.pre_conv = ConvBlock(decoder_dim, decoder_dim)

    def _compute_level_resolutions(
        self, image_h: int, image_w: int
    ) -> list[tuple[int, int]]:
        """Compute target resolution for each level.

        Level 0 (coarsest): H / 2^(L-1) x W / 2^(L-1)
        ...
        Level L-1 (finest): H x W
        """
        resolutions = []
        for l in range(self.num_levels):
            scale = 2 ** (self.num_levels - 1 - l)
            h = image_h // scale
            w = image_w // scale
            resolutions.append((max(h, 1), max(w, 1)))
        return resolutions

    def forward(
        self,
        image_tokens: Tensor,
        H_patch: int,
        W_patch: int,
        image_h: int | None = None,
        image_w: int | None = None,
    ) -> list[Tensor]:
        """
        Args:
            image_tokens: (B, N_patches, backbone_dim) per-view image tokens.
            H_patch, W_patch: patch grid dimensions.
            image_h, image_w: original image dimensions (for computing level resolutions).
                If None, estimated from patch grid and patch_size.
        Returns:
            features: list of L tensors, from coarsest to finest.
        """
        if image_h is None:
            image_h = H_patch * self.patch_size
        if image_w is None:
            image_w = W_patch * self.patch_size

        target_resolutions = self._compute_level_resolutions(image_h, image_w)

        # Reassemble to spatial feature map at patch resolution
        feat = self.reassemble(image_tokens, H_patch, W_patch)
        feat = self.pre_conv(feat)
        # feat: (B, decoder_dim, H_patch, W_patch)

        # Generate multi-scale features from coarsest to finest
        multi_scale_features = []
        x = feat
        for level in range(self.num_levels):
            target_h, target_w = target_resolutions[level]
            x = self.fusion_blocks[level](x, target_h, target_w, skip=feat)
            multi_scale_features.append(x)

        return multi_scale_features
