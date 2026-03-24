"""Evaluation metrics: PSNR, SSIM, LPIPS."""

import torch
from torch import Tensor


def psnr(pred: Tensor, target: Tensor, max_val: float = 1.0) -> Tensor:
    """Compute PSNR between predicted and target images.

    Args:
        pred: (..., C, H, W) predicted images.
        target: (..., C, H, W) target images.
        max_val: Maximum pixel value.
    Returns:
        Scalar PSNR value.
    """
    mse = (pred - target).pow(2).mean()
    return 10 * torch.log10(max_val**2 / mse.clamp(min=1e-10))


def _gaussian_kernel_1d(size: int, sigma: float, device: torch.device) -> Tensor:
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-coords.pow(2) / (2 * sigma**2))
    return g / g.sum()


def ssim(
    pred: Tensor,
    target: Tensor,
    window_size: int = 11,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
) -> Tensor:
    """Compute SSIM between predicted and target images.

    Args:
        pred: (B, C, H, W) predicted images in [0, 1].
        target: (B, C, H, W) target images in [0, 1].
    Returns:
        Scalar mean SSIM value.
    """
    device = pred.device
    C = pred.shape[1]

    # 1D Gaussian kernel
    kernel_1d = _gaussian_kernel_1d(window_size, 1.5, device)
    kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)
    kernel = kernel_2d.expand(C, 1, window_size, window_size).contiguous()

    pad = window_size // 2

    mu_x = torch.nn.functional.conv2d(pred, kernel, padding=pad, groups=C)
    mu_y = torch.nn.functional.conv2d(target, kernel, padding=pad, groups=C)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = torch.nn.functional.conv2d(pred * pred, kernel, padding=pad, groups=C) - mu_x_sq
    sigma_y_sq = torch.nn.functional.conv2d(target * target, kernel, padding=pad, groups=C) - mu_y_sq
    sigma_xy = torch.nn.functional.conv2d(pred * target, kernel, padding=pad, groups=C) - mu_xy

    numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)

    ssim_map = numerator / denominator
    return ssim_map.mean()
