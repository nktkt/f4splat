"""Evaluation script for F4Splat.

Evaluates novel view synthesis quality using PSNR, SSIM, and LPIPS metrics.
Supports multiple input view counts and target Gaussian budgets.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import F4SplatConfig, ModelConfig
from .data.dataset import MultiViewCollator, build_dataset, normalize_imagenet
from .gaussian.allocation import compute_threshold_for_budget
from .gaussian.renderer import compute_world_to_camera
from .loss.losses import LPIPSLoss
from .model.f4splat_model import F4Splat, build_model
from .utils.metrics import psnr, ssim


@torch.no_grad()
def evaluate(
    model: F4Splat,
    dataloader: DataLoader,
    device: torch.device,
    target_N_G: int | None = None,
    tau: float | None = None,
) -> dict[str, float]:
    """Evaluate model on a dataset.

    Args:
        model: trained F4Splat model.
        dataloader: evaluation data loader.
        device: compute device.
        target_N_G: optional target Gaussian budget.
        tau: optional threshold (overrides target_N_G).
    Returns:
        dict with average PSNR, SSIM, LPIPS, and Gaussian count.
    """
    model.eval()

    try:
        lpips_fn = LPIPSLoss().to(device)
    except ImportError:
        lpips_fn = None
        print("Warning: LPIPS not available, skipping LPIPS metric")

    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    total_n_gaussians = 0
    n_samples = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        ctx_images = batch["ctx_images"].to(device)  # (B, N_ctx, 3, H, W)
        tgt_images = batch["tgt_images"].to(device)  # (B, N_tgt, 3, H, W)
        tgt_K = batch["tgt_K"].to(device)
        tgt_T = batch["tgt_T"].to(device)

        B, N_ctx, C, H, W = ctx_images.shape
        N_tgt = tgt_images.shape[1]

        # Normalize for backbone, keep raw for RGB shortcut
        ctx_norm = normalize_imagenet(ctx_images.reshape(-1, C, H, W))
        ctx_norm = ctx_norm.reshape(B, N_ctx, C, H, W)

        for t in range(N_tgt):
            K_t = tgt_K[:, t]  # (B, 3, 3)
            T_t = tgt_T[:, t]  # (B, 4, 4)
            gt_img = tgt_images[:, t]  # (B, 3, H, W)

            output = model.forward_inference(
                ctx_images=ctx_norm,
                ctx_images_raw=ctx_images,
                target_K=K_t,
                target_T=T_t,
                image_h=H,
                image_w=W,
                target_N_G=target_N_G,
                tau=tau,
            )

            pred_img = output["rgb"].clamp(0, 1)  # (B, 3, H, W)

            # Count Gaussians
            if "valid_mask" in output["gaussians"]:
                n_gs = output["gaussians"]["valid_mask"].sum().item()
            else:
                n_gs = output["gaussians"]["centers"].shape[1] * B

            for b in range(B):
                total_psnr += psnr(pred_img[b:b+1], gt_img[b:b+1]).item()
                total_ssim += ssim(pred_img[b:b+1], gt_img[b:b+1]).item()
                if lpips_fn is not None:
                    total_lpips += lpips_fn(pred_img[b:b+1], gt_img[b:b+1]).item()
                total_n_gaussians += n_gs / B
                n_samples += 1

    if n_samples == 0:
        return {"psnr": 0, "ssim": 0, "lpips": 0, "n_gaussians": 0, "n_samples": 0}

    return {
        "psnr": total_psnr / n_samples,
        "ssim": total_ssim / n_samples,
        "lpips": total_lpips / n_samples,
        "n_gaussians": total_n_gaussians / n_samples,
        "n_samples": n_samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate F4Splat")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="re10k", choices=["re10k", "acid"])
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./eval_output")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--target-gaussians", type=int, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=1)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "config" in checkpoint:
        config = checkpoint["config"]
        model_config = config.model
    else:
        model_config = ModelConfig()
        model_config.image_height = args.image_size
        model_config.image_width = args.image_size

    # Build and load model
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    collator = MultiViewCollator()

    for n_views in args.n_views:
        print(f"\n--- Evaluating with {n_views} input views ---")

        dataset = build_dataset(
            args.dataset,
            args.data_root,
            split="test",
            image_h=args.image_size,
            image_w=args.image_size,
            n_context=n_views,
            n_target=1,
        )

        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collator,
        )

        results = evaluate(
            model, dataloader, device,
            target_N_G=args.target_gaussians,
            tau=args.tau,
        )

        print(f"  PSNR: {results['psnr']:.2f}")
        print(f"  SSIM: {results['ssim']:.4f}")
        print(f"  LPIPS: {results['lpips']:.4f}")
        print(f"  #GS: {results['n_gaussians']:.0f}")
        print(f"  Samples: {results['n_samples']}")

        all_results[f"{n_views}_views"] = results

    # Save results
    results_file = output_dir / "results.json"
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
