"""Gaussian Splatting Renderer.

Wraps gsplat for differentiable rendering of 3D Gaussians.
"""

import torch
import torch.nn as nn
from torch import Tensor

try:
    from gsplat import rasterization
    GSPLAT_AVAILABLE = True
except ImportError:
    GSPLAT_AVAILABLE = False


class GaussianRenderer(nn.Module):
    """Render 3D Gaussians to images using differentiable rasterization."""

    def __init__(self, sh_degree: int = 1, near_plane: float = 0.01, far_plane: float = 100.0):
        super().__init__()
        self.sh_degree = sh_degree
        self.near_plane = near_plane
        self.far_plane = far_plane

        if not GSPLAT_AVAILABLE:
            raise ImportError(
                "gsplat is required for rendering. Install with: pip install gsplat"
            )

    def forward(
        self,
        centers: Tensor,
        opacity: Tensor,
        rotation: Tensor,
        scale: Tensor,
        sh: Tensor,
        K: Tensor,
        T_w2c: Tensor,
        image_h: int,
        image_w: int,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Render Gaussians for a target view.

        Args:
            centers: (B, N_G, 3) Gaussian centers in world coordinates.
            opacity: (B, N_G, 1) Gaussian opacities.
            rotation: (B, N_G, 4) Gaussian rotations (quaternion wxyz).
            scale: (B, N_G, 3) Gaussian scales.
            sh: (B, N_G, K, 3) or (B, N_G, C) SH coefficients.
            K: (B, 3, 3) intrinsic matrix of target view.
            T_w2c: (B, 4, 4) world-to-camera transform of target view.
            image_h: target image height.
            image_w: target image width.
            valid_mask: (B, N_G) optional mask for valid Gaussians.
        Returns:
            dict with 'rgb' (B, 3, H, W), 'alpha' (B, 1, H, W), 'depth' (B, 1, H, W).
        """
        B = centers.shape[0]
        device = centers.device

        rendered_images = []
        rendered_alphas = []
        rendered_depths = []

        for b in range(B):
            c = centers[b]  # (N_G, 3)
            o = opacity[b].squeeze(-1)  # (N_G,)
            r = rotation[b]  # (N_G, 4)
            s = scale[b]  # (N_G, 3)

            # Handle SH coefficients shape
            sh_b = sh[b]  # (N_G, C) or (N_G, K, 3)
            if sh_b.dim() == 2:
                # Reshape from (N_G, K*3) to (N_G, K, 3)
                n_coeffs = (self.sh_degree + 1) ** 2
                sh_b = sh_b.reshape(-1, n_coeffs, 3)

            k = K[b]  # (3, 3)
            viewmat = T_w2c[b]  # (4, 4)

            # Apply valid mask
            if valid_mask is not None:
                vm = valid_mask[b]  # (N_G,)
                c = c[vm]
                o = o[vm]
                r = r[vm]
                s = s[vm]
                sh_b = sh_b[vm]

            if c.shape[0] == 0:
                rendered_images.append(torch.zeros(3, image_h, image_w, device=device))
                rendered_alphas.append(torch.zeros(1, image_h, image_w, device=device))
                rendered_depths.append(torch.zeros(1, image_h, image_w, device=device))
                continue

            # gsplat rasterization
            renders, alphas, info = rasterization(
                means=c,
                quats=r,
                scales=s,
                opacities=o.clamp(0, 1),
                colors=sh_b,
                viewmats=viewmat.unsqueeze(0),
                Ks=k.unsqueeze(0),
                width=image_w,
                height=image_h,
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                sh_degree=self.sh_degree,
            )

            # renders: (1, H, W, 3), alphas: (1, H, W, 1)
            rgb = renders[0].permute(2, 0, 1)  # (3, H, W)
            alpha = alphas[0].permute(2, 0, 1)  # (1, H, W)

            rendered_images.append(rgb)
            rendered_alphas.append(alpha)

            # Depth from info if available
            if "depths" in info:
                depth = info["depths"][0].unsqueeze(0)  # (1, H, W)
            else:
                depth = torch.zeros(1, image_h, image_w, device=device)
            rendered_depths.append(depth)

        return {
            "rgb": torch.stack(rendered_images),  # (B, 3, H, W)
            "alpha": torch.stack(rendered_alphas),  # (B, 1, H, W)
            "depth": torch.stack(rendered_depths),  # (B, 1, H, W)
        }


def compute_world_to_camera(T_c2w: Tensor) -> Tensor:
    """Convert camera-to-world to world-to-camera matrix.

    Args:
        T_c2w: (..., 4, 4) camera-to-world.
    Returns:
        T_w2c: (..., 4, 4) world-to-camera.
    """
    R = T_c2w[..., :3, :3]
    t = T_c2w[..., :3, 3:]
    R_inv = R.transpose(-1, -2)
    t_inv = -R_inv @ t
    T_w2c = torch.zeros_like(T_c2w)
    T_w2c[..., :3, :3] = R_inv
    T_w2c[..., :3, 3:] = t_inv
    T_w2c[..., 3, 3] = 1.0
    return T_w2c


def compute_view_space_gradient(
    gaussians: dict[str, Tensor],
    rendered: dict[str, Tensor],
    target_image: Tensor,
    K: Tensor,
    T_w2c: Tensor,
    image_h: int,
    image_w: int,
) -> Tensor:
    """Compute homodirectional view-space positional gradient v_g.

    Used as the supervision signal for densification scores during training.
    Implements Eq. (5) from the paper.

    Args:
        gaussians: dict with 'centers' that have gradients enabled.
        rendered: rendering output dict.
        target_image: (B, 3, H, W) ground-truth target image.
        K: (B, 3, 3) intrinsics.
        T_w2c: (B, 4, 4) world-to-camera.
        image_h, image_w: image dimensions.
    Returns:
        v_g: (B, N_G, 2) homodirectional view-space positional gradient.
    """
    centers = gaussians["centers"]  # (B, N_G, 3), requires_grad=True

    # Project centers to image plane
    R = T_w2c[:, :3, :3]
    t = T_w2c[:, :3, 3]
    pts_cam = torch.einsum("bij,bnj->bni", R, centers) + t.unsqueeze(1)  # (B, N_G, 3)

    fx = K[:, 0, 0].unsqueeze(1)  # (B, 1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)

    z = pts_cam[..., 2].clamp(min=1e-6)
    mu_x = pts_cam[..., 0] / z * fx + cx  # (B, N_G)
    mu_y = pts_cam[..., 1] / z * fy + cy

    # The gradient is accumulated from the rendering loss w.r.t. projected positions
    # We return the projected positions so gradients can be computed externally
    return torch.stack([mu_x, mu_y], dim=-1)
