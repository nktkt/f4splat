"""F4Splat: Main model combining all components.

Feed-Forward Predictive Densification for Feed-Forward 3D Gaussian Splatting.

Training pipeline:
  1. Geometry Backbone encodes multi-view context images -> image tokens + camera params.
  2. DPT Decoder produces multi-scale feature maps.
  3. Gaussian Center Head predicts depth maps -> 3D centers.
  4. Gaussian Parameter Head predicts attributes + densification scores.
  5. Spatially Adaptive Gaussian Allocation selects Gaussians based on threshold tau.
  6. Render selected Gaussians to target views for supervision.

Inference pipeline:
  Same but with user-specified Gaussian budget N_G -> compute tau via budget matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import ModelConfig
from ..gaussian.allocation import (
    allocate_gaussians_batch,
    compute_allocation_masks,
    compute_threshold_for_budget,
    sample_random_threshold,
)
from ..gaussian.renderer import GaussianRenderer, compute_world_to_camera
from ..utils.geometry import (
    align_target_intrinsic,
    align_target_pose,
    find_nearest_context_views,
)
from .backbone import GeometryBackbone
from .decoder import DPTDecoder
from .heads import GaussianCenterHead, GaussianParamHead


class F4Splat(nn.Module):
    """F4Splat: Feed-Forward Predictive Densification for 3DGS."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Geometry Backbone
        self.backbone = GeometryBackbone(
            dinov2_model=config.dinov2_model,
            dim=config.backbone_dim,
            num_heads=config.num_heads,
            num_attention_layers=config.num_attention_layers,
            num_camera_tokens=config.num_camera_tokens,
            num_register_tokens=config.num_register_tokens,
            camera_extra_layers=config.camera_extra_layers,
        )

        # DPT Decoder (shared backbone for both heads)
        self.decoder = DPTDecoder(
            backbone_dim=config.backbone_dim,
            decoder_dim=config.decoder_hidden_dim,
            num_levels=config.num_levels,
            patch_size=config.patch_size,
        )

        # Gaussian Center Head
        self.center_head = GaussianCenterHead(
            decoder_dim=config.decoder_hidden_dim,
            num_levels=config.num_levels,
        )

        # Gaussian Parameter Head
        self.param_head = GaussianParamHead(
            decoder_dim=config.decoder_hidden_dim,
            num_levels=config.num_levels,
            sh_degree=config.sh_degree,
        )

        # Renderer
        self.renderer = GaussianRenderer(sh_degree=config.sh_degree)

    def encode(
        self,
        images_norm: Tensor,
        images_raw: Tensor,
        n_views: int,
    ) -> dict[str, Tensor | list[Tensor] | dict[str, Tensor]]:
        """Encode context images and predict Gaussian parameters.

        Args:
            images_norm: (B * N_ctx, 3, H, W) ImageNet-normalized images for backbone.
            images_raw: (B * N_ctx, 3, H, W) original [0,1] images for RGB shortcut.
            n_views: number of context views N_ctx.
        Returns:
            dict with camera_params, depth_maps, param_maps, score_maps, gaussian_maps.
        """
        B_total = images_norm.shape[0]
        B = B_total // n_views
        H, W = images_norm.shape[-2:]

        H_patch = H // self.config.patch_size
        W_patch = W // self.config.patch_size

        # 1. Backbone: encode images -> tokens + camera params
        backbone_out = self.backbone(images_norm, n_views)
        image_tokens = backbone_out["image_tokens"]  # (B, N_ctx, N_patches, C)
        camera_params = backbone_out["camera_params"]

        # Set principal point in K
        camera_params["K"][..., 0, 2] = W / 2.0
        camera_params["K"][..., 1, 2] = H / 2.0

        # 2. Decoder: image tokens -> multi-scale feature maps
        tokens_flat = image_tokens.reshape(B * n_views, -1, self.config.backbone_dim)
        multi_scale_features = self.decoder(
            tokens_flat, H_patch, W_patch, image_h=H, image_w=W
        )
        # Each: (B*N_ctx, decoder_dim, H_l, W_l)

        # 3. Center Head: predict depth maps
        depth_maps = self.center_head(multi_scale_features)

        # 4. Parameter Head: predict Gaussian params + densification scores
        # Use original (non-normalized) images for RGB shortcut
        param_maps, score_maps = self.param_head(multi_scale_features, images_raw)

        # Parse parameters — apply RGB shortcut at ALL levels
        gaussian_maps = []
        for l in range(self.config.num_levels):
            parsed = self.param_head.parse_params(param_maps[l], rgb=images_raw)
            gaussian_maps.append(parsed)

        # Reshape score maps to (B, N_ctx, 1, H_l, W_l)
        score_maps_reshaped = []
        for s in score_maps:
            H_l, W_l = s.shape[-2:]
            score_maps_reshaped.append(s.view(B, n_views, 1, H_l, W_l))

        return {
            "camera_params": camera_params,
            "depth_maps": depth_maps,
            "param_maps": param_maps,
            "score_maps": score_maps,
            "score_maps_reshaped": score_maps_reshaped,
            "gaussian_maps": gaussian_maps,
        }

    def build_gaussians(
        self,
        encoded: dict,
        n_views: int,
        image_h: int,
        image_w: int,
        tau: float | None = None,
        target_N_G: int | None = None,
    ) -> dict[str, Tensor]:
        """Build 3D Gaussian representation from encoded predictions."""
        score_maps = encoded["score_maps_reshaped"]
        depth_maps = encoded["depth_maps"]
        gaussian_maps = encoded["gaussian_maps"]
        camera_params = encoded["camera_params"]

        K = camera_params["K"]
        T = camera_params["T"]

        # Determine threshold
        if tau is None and target_N_G is not None:
            tau = compute_threshold_for_budget(
                score_maps, self.config.num_levels, target_N_G
            )
        elif tau is None:
            tau = 2.0  # Default

        # Compute allocation masks
        masks = compute_allocation_masks(
            score_maps, tau, self.config.num_levels
        )

        # Allocate Gaussians
        gaussians = allocate_gaussians_batch(
            gaussian_maps, depth_maps, masks, K, T, image_h, image_w
        )

        return gaussians

    def render_target(
        self,
        gaussians: dict[str, Tensor],
        K_tgt: Tensor,
        T_tgt: Tensor,
        image_h: int,
        image_w: int,
    ) -> dict[str, Tensor]:
        """Render Gaussians to a target view."""
        T_w2c = compute_world_to_camera(T_tgt)

        return self.renderer(
            centers=gaussians["centers"],
            opacity=gaussians["opacity"],
            rotation=gaussians["rotation"],
            scale=gaussians["scale"],
            sh=gaussians["sh"],
            K=K_tgt,
            T_w2c=T_w2c,
            image_h=image_h,
            image_w=image_w,
            valid_mask=gaussians.get("valid_mask"),
        )

    def _gather_by_index(self, tensor: Tensor, indices: Tensor) -> Tensor:
        """Gather rows from (B, N, ...) using per-batch indices (B,).

        Args:
            tensor: (B, N, ...) source tensor.
            indices: (B,) indices to gather.
        Returns:
            (B, ...) gathered tensor.
        """
        B = tensor.shape[0]
        idx = indices.view(B, *([1] * (tensor.dim() - 1)))
        idx = idx.expand(-1, *tensor.shape[2:])
        return tensor.gather(1, idx.unsqueeze(1)).squeeze(1)

    def forward_train(
        self,
        ctx_images: Tensor,
        ctx_images_raw: Tensor,
        tgt_images: Tensor,
        ctx_T_gt: Tensor,
        tgt_T_gt: Tensor,
        ctx_K_gt: Tensor,
        tgt_K_gt: Tensor,
        tau: float | None = None,
    ) -> dict[str, Tensor]:
        """Training forward pass.

        Args:
            ctx_images: (B, N_ctx, 3, H, W) ImageNet-normalized context images.
            ctx_images_raw: (B, N_ctx, 3, H, W) original [0,1] context images.
            tgt_images: (B, N_tgt, 3, H, W) target (novel view) images in [0,1].
            ctx_T_gt: (B, N_ctx, 4, 4) GT context camera-to-world.
            tgt_T_gt: (B, N_tgt, 4, 4) GT target camera-to-world.
            ctx_K_gt: (B, N_ctx, 3, 3) GT context intrinsics.
            tgt_K_gt: (B, N_tgt, 3, 3) GT target intrinsics.
            tau: optional threshold. If None, randomly sampled.
        """
        B, N_ctx, C, H, W = ctx_images.shape
        N_tgt = tgt_images.shape[1]

        if tau is None:
            tau = sample_random_threshold()

        # Flatten context images for backbone
        ctx_norm_flat = ctx_images.reshape(B * N_ctx, C, H, W)
        ctx_raw_flat = ctx_images_raw.reshape(B * N_ctx, C, H, W)

        # Encode
        encoded = self.encode(ctx_norm_flat, ctx_raw_flat, N_ctx)
        camera_params = encoded["camera_params"]

        # Build Gaussians
        gaussians = self.build_gaussians(
            encoded, N_ctx, image_h=H, image_w=W, tau=tau
        )

        # Align target poses to predicted coordinate system
        pred_T = camera_params["T"]  # (B, N_ctx, 4, 4)
        pred_focal = camera_params["focal"]  # (B, N_ctx)

        rendered_list = []
        aligned_targets = []

        for t in range(N_tgt):
            tgt_T_t = tgt_T_gt[:, t]
            tgt_K_t = tgt_K_gt[:, t]

            # Find nearest context views (vectorized)
            idx_n1, idx_n2 = find_nearest_context_views(ctx_T_gt, tgt_T_t)

            # Gather using advanced indexing
            T_gt_n1 = self._gather_by_index(ctx_T_gt, idx_n1)
            T_gt_n2 = self._gather_by_index(ctx_T_gt, idx_n2)
            T_pred_n1 = self._gather_by_index(pred_T, idx_n1)
            T_pred_n2 = self._gather_by_index(pred_T, idx_n2)

            # Align target pose
            T_tgt_aligned = align_target_pose(
                tgt_T_t, T_gt_n1, T_gt_n2, T_pred_n1, T_pred_n2
            )

            # Align target focal length
            f_ctx_gt = self._gather_by_index(
                ctx_K_gt[:, :, 0, 0].unsqueeze(-1), idx_n1
            ).squeeze(-1)
            f_ctx_pred = self._gather_by_index(
                pred_focal.unsqueeze(-1), idx_n1
            ).squeeze(-1)
            f_tgt_gt = tgt_K_t[:, 0, 0]
            f_tgt_aligned = align_target_intrinsic(f_tgt_gt, f_ctx_gt, f_ctx_pred)

            K_tgt_aligned = tgt_K_t.clone()
            K_tgt_aligned[:, 0, 0] = f_tgt_aligned
            K_tgt_aligned[:, 1, 1] = f_tgt_aligned

            # Render
            rendered = self.render_target(
                gaussians, K_tgt_aligned, T_tgt_aligned, H, W
            )
            rendered_list.append(rendered["rgb"])
            aligned_targets.append(tgt_images[:, t])

        rendered_images = torch.stack(rendered_list, dim=1)
        target_images = torch.stack(aligned_targets, dim=1)

        return {
            "rendered_images": rendered_images,
            "target_images": target_images,
            "pred_camera_T": camera_params["T"],
            "gt_camera_T": ctx_T_gt,
            "gaussians": gaussians,
            "score_maps": encoded["score_maps"],
            "score_maps_reshaped": encoded["score_maps_reshaped"],
            "depth_maps": encoded["depth_maps"],
            "gaussian_maps": encoded["gaussian_maps"],
            "tau": tau,
        }

    @torch.no_grad()
    def forward_inference(
        self,
        ctx_images: Tensor,
        ctx_images_raw: Tensor,
        target_K: Tensor,
        target_T: Tensor,
        image_h: int,
        image_w: int,
        target_N_G: int | None = None,
        tau: float | None = None,
    ) -> dict[str, Tensor]:
        """Inference forward pass."""
        B, N_ctx, C, H, W = ctx_images.shape

        ctx_norm_flat = ctx_images.reshape(B * N_ctx, C, H, W)
        ctx_raw_flat = ctx_images_raw.reshape(B * N_ctx, C, H, W)
        encoded = self.encode(ctx_norm_flat, ctx_raw_flat, N_ctx)

        gaussians = self.build_gaussians(
            encoded, N_ctx, image_h=H, image_w=W,
            tau=tau, target_N_G=target_N_G,
        )

        rendered = self.render_target(
            gaussians, target_K, target_T, image_h, image_w
        )

        return {
            **rendered,
            "gaussians": gaussians,
            "camera_params": encoded["camera_params"],
        }


def build_model(config: ModelConfig) -> F4Splat:
    """Build F4Splat model from config."""
    return F4Splat(config)
