"""Loss functions for F4Splat training.

L^total = w_render * L^render + w_score * L^score + w_camera * L^camera + w_scene * L^scene

- L^render: MSE + λ_lpips * LPIPS (rendering quality)
- L^score: L1 loss between predicted and GT densification scores (Eq. 6)
- L^camera: camera parameter estimation loss (from VGGT)
- L^scene: scene-scale regularization (average distance of centers from origin → 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    import lpips as lpips_lib
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


class LPIPSLoss(nn.Module):
    """Perceptual loss using LPIPS."""

    def __init__(self, net: str = "vgg"):
        super().__init__()
        if not LPIPS_AVAILABLE:
            raise ImportError("lpips is required. Install with: pip install lpips")
        self.loss_fn = lpips_lib.LPIPS(net=net)
        # Freeze LPIPS network
        for param in self.loss_fn.parameters():
            param.requires_grad = False

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            pred: (B, 3, H, W) predicted images in [0, 1].
            target: (B, 3, H, W) target images in [0, 1].
        Returns:
            Scalar LPIPS loss.
        """
        # LPIPS expects inputs in [-1, 1]
        return self.loss_fn(pred * 2 - 1, target * 2 - 1).mean()


class RenderingLoss(nn.Module):
    """Combined MSE + LPIPS rendering loss.

    L^render = w_mse * MSE(pred, target) + w_lpips * LPIPS(pred, target)
    """

    def __init__(self, mse_weight: float = 1.0, lpips_weight: float = 0.05):
        super().__init__()
        self.mse_weight = mse_weight
        self.lpips_weight = lpips_weight

        if lpips_weight > 0:
            self.lpips = LPIPSLoss()
        else:
            self.lpips = None

    def forward(self, pred: Tensor, target: Tensor) -> dict[str, Tensor]:
        """
        Args:
            pred: (B, 3, H, W) predicted images in [0, 1].
            target: (B, 3, H, W) target images in [0, 1].
        Returns:
            dict with 'total', 'mse', 'lpips' losses.
        """
        mse_loss = F.mse_loss(pred, target)

        if self.lpips is not None and self.lpips_weight > 0:
            lpips_loss = self.lpips(pred, target)
        else:
            lpips_loss = torch.tensor(0.0, device=pred.device)

        total = self.mse_weight * mse_loss + self.lpips_weight * lpips_loss

        return {
            "total": total,
            "mse": mse_loss.detach(),
            "lpips": lpips_loss.detach(),
        }


class DensificationScoreLoss(nn.Module):
    """L1 loss between predicted and GT densification scores (Eq. 6).

    L^score = E_{g_g ∈ G} [|d̂_g - d_g|]

    where d_g = log(1 + 10^4 * ||v_g||_2) is the log-scaled gradient norm.
    """

    def __init__(self):
        super().__init__()

    def compute_gt_score(
        self,
        grad_norms: Tensor,
    ) -> Tensor:
        """Compute ground-truth densification score from gradient norms.

        d_g = log(1 + 10^4 * ||v_g||_2)

        Args:
            grad_norms: (...) accumulated gradient norms ||v_g||_2.
        Returns:
            d_g: (...) densification scores.
        """
        return torch.log(1.0 + 1e4 * grad_norms)

    def forward(
        self,
        predicted_scores: Tensor,
        gt_scores: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            predicted_scores: (...) predicted densification scores d̂_g.
            gt_scores: (...) ground-truth densification scores d_g.
            mask: optional (...) valid mask.
        Returns:
            Scalar L1 loss.
        """
        loss = (predicted_scores - gt_scores).abs()
        if mask is not None:
            loss = loss[mask]
        return loss.mean()


class CameraLoss(nn.Module):
    """Camera parameter estimation loss.

    Combined rotation and translation loss following VGGT.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred_T: Tensor,
        gt_T: Tensor,
    ) -> Tensor:
        """
        Args:
            pred_T: (B, N_ctx, 4, 4) predicted camera-to-world.
            gt_T: (B, N_ctx, 4, 4) GT camera-to-world.
        Returns:
            Scalar camera loss.
        """
        # Rotation loss: geodesic distance
        R_pred = pred_T[..., :3, :3]
        R_gt = gt_T[..., :3, :3]

        # Relative rotation error
        R_rel = R_pred.transpose(-1, -2) @ R_gt
        # Trace-based angle: cos(θ) = (trace(R_rel) - 1) / 2
        trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
        cos_angle = (trace - 1) / 2
        cos_angle = cos_angle.clamp(-1 + 1e-7, 1 - 1e-7)
        rot_loss = torch.acos(cos_angle).mean()

        # Translation loss: L2
        t_pred = pred_T[..., :3, 3]
        t_gt = gt_T[..., :3, 3]
        trans_loss = F.mse_loss(t_pred, t_gt)

        return rot_loss + trans_loss


class SceneScaleRegularization(nn.Module):
    """Scene-scale regularization (Section 3.3).

    L^scene = |1/|G| * Σ ||μ_g||_2 - 1|

    Normalizes the average distance of Gaussian centers from origin to 1.
    Applied independently to each level.
    """

    def __init__(self):
        super().__init__()

    def forward(self, centers: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """
        Args:
            centers: (B, N_G, 3) Gaussian centers.
            valid_mask: optional (B, N_G) mask.
        Returns:
            Scalar regularization loss.
        """
        norms = centers.norm(dim=-1)  # (B, N_G)

        if valid_mask is not None:
            # Mean over valid Gaussians per batch
            norms = norms * valid_mask.float()
            counts = valid_mask.float().sum(dim=-1).clamp(min=1)
            mean_norm = norms.sum(dim=-1) / counts  # (B,)
        else:
            mean_norm = norms.mean(dim=-1)  # (B,)

        return (mean_norm - 1.0).abs().mean()


class F4SplatLoss(nn.Module):
    """Combined training loss for F4Splat.

    L^total = w_render * L^render + w_score * L^score
            + w_camera * L^camera + w_scene * L^scene
    """

    def __init__(
        self,
        w_render: float = 1.0,
        w_score: float = 1e-4,
        w_camera: float = 10.0,
        w_scene: float = 1e-2,
        mse_weight: float = 1.0,
        lpips_weight: float = 0.05,
    ):
        super().__init__()
        self.w_render = w_render
        self.w_score = w_score
        self.w_camera = w_camera
        self.w_scene = w_scene

        self.render_loss = RenderingLoss(mse_weight, lpips_weight)
        self.score_loss = DensificationScoreLoss()
        self.camera_loss = CameraLoss()
        self.scene_reg = SceneScaleRegularization()

    def forward(
        self,
        pred_images: Tensor,
        target_images: Tensor,
        pred_scores: Tensor | None = None,
        gt_scores: Tensor | None = None,
        score_mask: Tensor | None = None,
        pred_camera_T: Tensor | None = None,
        gt_camera_T: Tensor | None = None,
        gaussian_centers: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute total training loss.

        Returns dict with individual loss components and total.
        """
        losses = {}

        # Rendering loss
        render_out = self.render_loss(pred_images, target_images)
        losses["render"] = render_out["total"]
        losses["render_mse"] = render_out["mse"]
        losses["render_lpips"] = render_out["lpips"]

        # Densification score loss
        if pred_scores is not None and gt_scores is not None:
            losses["score"] = self.score_loss(pred_scores, gt_scores, score_mask)
        else:
            losses["score"] = torch.tensor(0.0, device=pred_images.device)

        # Camera loss
        if pred_camera_T is not None and gt_camera_T is not None:
            losses["camera"] = self.camera_loss(pred_camera_T, gt_camera_T)
        else:
            losses["camera"] = torch.tensor(0.0, device=pred_images.device)

        # Scene-scale regularization
        if gaussian_centers is not None:
            losses["scene"] = self.scene_reg(gaussian_centers, valid_mask)
        else:
            losses["scene"] = torch.tensor(0.0, device=pred_images.device)

        # Total
        losses["total"] = (
            self.w_render * losses["render"]
            + self.w_score * losses["score"]
            + self.w_camera * losses["camera"]
            + self.w_scene * losses["scene"]
        )

        return losses
