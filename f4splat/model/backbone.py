"""Geometry Backbone: DINOv2 encoder + VGGT-style frame-wise/global attention.

Encodes multi-view images and predicts camera parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


# ---------------------------------------------------------------------------
# Attention blocks
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Standard multi-head self-attention with optional causal masking."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0
        )
        x = attn.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Frame-wise and Global attention layers
# ---------------------------------------------------------------------------

class FrameWiseAttention(nn.Module):
    """Self-attention within each frame independently."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.block = TransformerBlock(dim, num_heads, mlp_ratio)

    def forward(self, tokens: Tensor, n_views: int) -> Tensor:
        """
        Args:
            tokens: (B, N_views * N_tokens, C) all views' tokens concatenated.
            n_views: number of views.
        Returns:
            (B, N_views * N_tokens, C).
        """
        B, total, C = tokens.shape
        n_tokens = total // n_views

        # Reshape to (B * N_views, N_tokens, C) for per-frame attention
        tokens = rearrange(tokens, "b (v n) c -> (b v) n c", v=n_views)
        tokens = self.block(tokens)
        tokens = rearrange(tokens, "(b v) n c -> b (v n) c", v=n_views)
        return tokens


class GlobalAttention(nn.Module):
    """Self-attention across all frames' tokens."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.block = TransformerBlock(dim, num_heads, mlp_ratio)

    def forward(self, tokens: Tensor, n_views: int) -> Tensor:
        """
        Args:
            tokens: (B, N_views * N_tokens, C).
            n_views: unused, kept for interface consistency.
        Returns:
            (B, N_views * N_tokens, C).
        """
        return self.block(tokens)


# ---------------------------------------------------------------------------
# DINOv2 Patch Encoder
# ---------------------------------------------------------------------------

class DINOv2Encoder(nn.Module):
    """Wrapper around DINOv2 ViT to extract patch tokens."""

    def __init__(self, model_name: str = "dinov2_vitl14", freeze: bool = True):
        super().__init__()
        self.model = torch.hub.load(
            "facebookresearch/dinov2", model_name, pretrained=True
        )
        self.embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_size

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

        self._frozen = freeze

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen:
            self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        """Extract patch tokens from images.

        Args:
            images: (B, 3, H, W) normalized images.
        Returns:
            tokens: (B, N_patches, embed_dim) patch tokens.
        """
        # DINOv2 forward_features returns dict with 'x_norm_patchtokens'
        features = self.model.forward_features(images)
        return features["x_norm_patchtokens"]


# ---------------------------------------------------------------------------
# Camera Head
# ---------------------------------------------------------------------------

class CameraHead(nn.Module):
    """Predict camera intrinsic and extrinsic parameters from camera tokens.

    Outputs per-view: focal length (1), rotation as 6D repr (6), translation (3).
    Total: 10 parameters per view.
    """

    def __init__(self, dim: int, num_heads: int, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(dim, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(dim)
        # Output: focal_length(1) + rotation_6d(6) + translation(3) = 10
        self.proj = nn.Linear(dim, 10)

    def forward(self, camera_tokens: Tensor) -> dict[str, Tensor]:
        """
        Args:
            camera_tokens: (B, N_ctx, dim) camera tokens per view.
        Returns:
            dict with 'K' (B, N_ctx, 3, 3), 'T' (B, N_ctx, 4, 4).
        """
        B, N, C = camera_tokens.shape

        x = camera_tokens
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        params = self.proj(x)  # (B, N, 10)

        focal = F.softplus(params[..., :1])  # (B, N, 1), positive focal length
        rot_6d = params[..., 1:7]  # (B, N, 6)
        trans = params[..., 7:10]  # (B, N, 3)

        # 6D rotation to rotation matrix
        R = rotation_6d_to_matrix(rot_6d)  # (B, N, 3, 3)

        # Build intrinsic K (assume principal point at center, square pixels)
        K = torch.zeros(B, N, 3, 3, device=params.device, dtype=params.dtype)
        K[..., 0, 0] = focal[..., 0]
        K[..., 1, 1] = focal[..., 0]
        K[..., 2, 2] = 1.0
        # Principal point: will be set based on image size at render time

        # Build extrinsic T (camera-to-world)
        T = torch.eye(4, device=params.device, dtype=params.dtype)
        T = T.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()
        T[..., :3, :3] = R
        T[..., :3, 3] = trans

        return {"K": K, "T": T, "focal": focal.squeeze(-1)}


def rotation_6d_to_matrix(d6: Tensor) -> Tensor:
    """Convert 6D rotation representation to rotation matrix.

    Args:
        d6: (..., 6) 6D rotation.
    Returns:
        R: (..., 3, 3) rotation matrix.
    """
    a1 = d6[..., :3]
    a2 = d6[..., 3:]

    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-2)


# ---------------------------------------------------------------------------
# Full Geometry Backbone
# ---------------------------------------------------------------------------

class GeometryBackbone(nn.Module):
    """VGGT-style geometry backbone.

    1. DINOv2 encodes each view's patches independently.
    2. Concatenate with learnable camera and register tokens.
    3. Alternate frame-wise and global self-attention.
    4. Camera head predicts camera parameters from camera tokens.
    """

    def __init__(
        self,
        dinov2_model: str = "dinov2_vitl14",
        dim: int = 1024,
        num_heads: int = 16,
        num_attention_layers: int = 24,
        num_camera_tokens: int = 1,
        num_register_tokens: int = 8,
        camera_extra_layers: int = 4,
        freeze_patch_embed: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_camera_tokens = num_camera_tokens
        self.num_register_tokens = num_register_tokens

        # DINOv2 encoder
        self.encoder = DINOv2Encoder(dinov2_model, freeze=freeze_patch_embed)
        encoder_dim = self.encoder.embed_dim
        self.patch_size = self.encoder.patch_size

        # Project encoder output to backbone dim if needed
        self.patch_proj = nn.Identity()
        if encoder_dim != dim:
            self.patch_proj = nn.Linear(encoder_dim, dim)

        # Learnable tokens for reference view
        self.ref_camera_token = nn.Parameter(torch.randn(1, num_camera_tokens, dim) * 0.02)
        self.ref_register_token = nn.Parameter(torch.randn(1, num_register_tokens, dim) * 0.02)

        # Shared tokens for non-reference views
        self.shared_camera_token = nn.Parameter(torch.randn(1, num_camera_tokens, dim) * 0.02)
        self.shared_register_token = nn.Parameter(torch.randn(1, num_register_tokens, dim) * 0.02)

        # Alternating frame-wise and global attention layers
        self.layers = nn.ModuleList()
        for i in range(num_attention_layers):
            if i % 2 == 0:
                self.layers.append(FrameWiseAttention(dim, num_heads))
            else:
                self.layers.append(GlobalAttention(dim, num_heads))

        # Camera head
        self.camera_head = CameraHead(dim, num_heads, camera_extra_layers)

    def _prepare_tokens(
        self, patch_tokens: Tensor, n_views: int
    ) -> tuple[Tensor, int, int]:
        """Concatenate patch tokens with camera and register tokens per view.

        Args:
            patch_tokens: (B * N_views, N_patches, C) encoded patches.
            n_views: number of context views.
        Returns:
            tokens: (B, N_views * N_tokens_per_view, C).
            n_patches: number of patch tokens per view.
            n_tokens_per_view: total tokens per view.
        """
        BN, n_patches, C = patch_tokens.shape
        B = BN // n_views

        patch_tokens = patch_tokens.reshape(B, n_views, n_patches, C)

        n_extra = self.num_camera_tokens + self.num_register_tokens
        n_tokens_per_view = n_patches + n_extra

        all_tokens = []
        for v in range(n_views):
            img_tok = patch_tokens[:, v]  # (B, n_patches, C)

            if v == 0:
                cam_tok = self.ref_camera_token.expand(B, -1, -1)
                reg_tok = self.ref_register_token.expand(B, -1, -1)
            else:
                cam_tok = self.shared_camera_token.expand(B, -1, -1)
                reg_tok = self.shared_register_token.expand(B, -1, -1)

            # Concat: [image_tokens, camera_tokens, register_tokens]
            view_tokens = torch.cat([img_tok, cam_tok, reg_tok], dim=1)
            all_tokens.append(view_tokens)

        tokens = torch.cat(all_tokens, dim=1)  # (B, N_views * n_tokens_per_view, C)
        return tokens, n_patches, n_tokens_per_view

    def _extract_tokens(
        self,
        tokens: Tensor,
        n_views: int,
        n_patches: int,
        n_tokens_per_view: int,
    ) -> tuple[Tensor, Tensor]:
        """Extract image and camera tokens from combined tokens.

        Returns:
            image_tokens: (B, N_views, n_patches, C).
            camera_tokens: (B, N_views, C).
        """
        B = tokens.shape[0]
        tokens = tokens.reshape(B, n_views, n_tokens_per_view, -1)

        image_tokens = tokens[:, :, :n_patches]
        camera_tokens = tokens[:, :, n_patches:n_patches + self.num_camera_tokens]
        camera_tokens = camera_tokens.squeeze(2)  # (B, N_views, C) if num_camera_tokens=1

        return image_tokens, camera_tokens

    def forward(
        self, images: Tensor, n_views: int
    ) -> dict[str, Tensor]:
        """
        Args:
            images: (B * N_views, 3, H, W) input images (normalized).
            n_views: number of context views.
        Returns:
            dict with:
                'image_tokens': (B, N_views, N_patches, C) encoded image features.
                'camera_params': dict with 'K', 'T', 'focal'.
        """
        # 1. Encode patches with DINOv2
        patch_tokens = self.encoder(images)  # (B*N, n_patches, encoder_dim)
        patch_tokens = self.patch_proj(patch_tokens)  # (B*N, n_patches, dim)

        # 2. Prepare combined tokens
        tokens, n_patches, n_tokens_per_view = self._prepare_tokens(
            patch_tokens, n_views
        )

        # 3. Alternating attention layers
        for layer in self.layers:
            tokens = layer(tokens, n_views)

        # 4. Extract image and camera tokens
        image_tokens, camera_tokens = self._extract_tokens(
            tokens, n_views, n_patches, n_tokens_per_view
        )

        # 5. Camera parameter prediction
        camera_params = self.camera_head(camera_tokens)

        return {
            "image_tokens": image_tokens,
            "camera_params": camera_params,
        }
