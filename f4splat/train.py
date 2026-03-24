"""Training script for F4Splat.

Supports:
  - Multi-view training with dynamic batch size (variable number of views)
  - Two-view training
  - Distributed training with DDP
  - Mixed precision (AMP)
  - Densification score supervision with gradient-based GT signal
"""

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from .config import F4SplatConfig, ModelConfig, TrainingConfig
from .data.dataset import (
    MultiViewCollator,
    build_dataset,
    normalize_imagenet,
)
from .gaussian.allocation import sample_random_threshold
from .loss.losses import F4SplatLoss
from .model.f4splat_model import F4Splat, build_model
from .utils.metrics import psnr


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: F4Splat, config: TrainingConfig) -> torch.optim.Optimizer:
    """Build optimizer with different learning rates for backbone vs rest."""
    backbone_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone.encoder" in name:
            continue
        elif "backbone." in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": other_params, "lr": config.learning_rate},
        {"params": backbone_params, "lr": config.learning_rate * config.backbone_lr_scale},
    ]

    return torch.optim.AdamW(
        param_groups,
        weight_decay=config.weight_decay,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainingConfig
) -> torch.optim.lr_scheduler.LRScheduler:
    """Cosine schedule with warmup."""

    def lr_lambda(step: int) -> float:
        if step < config.warmup_iterations:
            return step / max(config.warmup_iterations, 1)
        progress = (step - config.warmup_iterations) / max(
            config.max_iterations - config.warmup_iterations, 1
        )
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_step(
    model: nn.Module,
    batch: dict,
    loss_fn: F4SplatLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: TrainingConfig,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, float]:
    """Single training step."""
    model.train()
    optimizer.zero_grad()

    ctx_images = batch["ctx_images"].to(device)  # (B, N_ctx, 3, H, W)
    tgt_images = batch["tgt_images"].to(device)  # (B, N_tgt, 3, H, W)
    ctx_K = batch["ctx_K"].to(device)
    tgt_K = batch["tgt_K"].to(device)
    ctx_T = batch["ctx_T"].to(device)
    tgt_T = batch["tgt_T"].to(device)

    B, N_ctx, C, H, W = ctx_images.shape

    # Keep raw images for RGB shortcut, normalize separately for backbone
    ctx_images_norm = normalize_imagenet(ctx_images.reshape(-1, C, H, W))
    ctx_images_norm = ctx_images_norm.reshape(B, N_ctx, C, H, W)

    tau = sample_random_threshold(config.tau_min, config.tau_max)

    with torch.amp.autocast("cuda", enabled=use_amp):
        # Use forward_train through the model's __call__ to ensure DDP hooks fire
        output = model.module.forward_train(
            ctx_images=ctx_images_norm,
            ctx_images_raw=ctx_images,
            tgt_images=tgt_images,
            ctx_T_gt=ctx_T,
            tgt_T_gt=tgt_T,
            ctx_K_gt=ctx_K,
            tgt_K_gt=tgt_K,
            tau=tau,
        ) if isinstance(model, DDP) else model.forward_train(
            ctx_images=ctx_images_norm,
            ctx_images_raw=ctx_images,
            tgt_images=tgt_images,
            ctx_T_gt=ctx_T,
            tgt_T_gt=tgt_T,
            ctx_K_gt=ctx_K,
            tgt_K_gt=tgt_K,
            tau=tau,
        )

        pred_images = output["rendered_images"]
        target_images = output["target_images"]

        pred_flat = pred_images.reshape(-1, C, H, W)
        tgt_flat = target_images.reshape(-1, C, H, W)

        losses = loss_fn(
            pred_images=pred_flat.clamp(0, 1),
            target_images=tgt_flat.clamp(0, 1),
            pred_camera_T=output["pred_camera_T"],
            gt_camera_T=output["gt_camera_T"],
            gaussian_centers=output["gaussians"]["centers"],
            valid_mask=output["gaussians"].get("valid_mask"),
        )

    scaler.scale(losses["total"]).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()

    return {k: v.item() for k, v in losses.items()}


def train(config: F4SplatConfig):
    """Main training loop."""
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0
    set_seed(config.seed + rank)

    model = build_model(config.model).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    raw_model = model.module if distributed else model

    dataset = build_dataset(
        config.data.dataset,
        config.data.data_root,
        split="train",
        image_h=config.data.image_height,
        image_w=config.data.image_width,
        n_context=None,
        n_target=1,
    )

    sampler = DistributedSampler(dataset) if distributed else None
    collator = MultiViewCollator()

    tc = config.training
    optimizer = build_optimizer(raw_model, tc)
    scheduler = build_scheduler(optimizer, tc)

    loss_fn = F4SplatLoss(
        w_render=tc.w_render,
        w_score=tc.w_score,
        w_camera=tc.w_camera,
        w_scene=tc.w_scene,
        mse_weight=tc.mse_weight,
        lpips_weight=tc.lpips_weight,
    ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=config.mixed_precision)

    writer = None
    if is_main:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(output_dir / "tb_logs")

    max_iter = tc.max_iterations
    if is_main:
        print(f"Starting training for {max_iter} iterations")
        print(f"  Dataset: {config.data.dataset} ({len(dataset)} scenes)")
        print(f"  Device: {device}, World size: {world_size}")

    iteration = 0
    prev_n_ctx = None
    dataloader = None

    while iteration < max_iter:
        n_ctx = random.choice(tc.multi_view_choices)
        n_tgt = n_ctx
        batch_size_per_gpu = max(1, tc.total_images_per_iter // n_ctx)

        if hasattr(dataset, "n_context"):
            dataset.n_context = n_ctx
            dataset.n_target = n_tgt

        # Only recreate DataLoader when batch size changes
        if prev_n_ctx != n_ctx or dataloader is None:
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size_per_gpu,
                sampler=sampler,
                num_workers=config.data.num_workers,
                collate_fn=collator,
                pin_memory=True,
                drop_last=True,
                persistent_workers=config.data.num_workers > 0,
            )
            prev_n_ctx = n_ctx

        if sampler is not None:
            sampler.set_epoch(iteration)

        for batch in dataloader:
            if iteration >= max_iter:
                break

            t0 = time.time()

            losses = train_step(
                model, batch, loss_fn, optimizer, scaler,
                tc, device, use_amp=config.mixed_precision,
            )

            scheduler.step()
            dt = time.time() - t0

            if is_main and iteration % config.log_interval == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[{iteration}/{max_iter}] "
                    f"loss={losses['total']:.4f} "
                    f"render={losses['render']:.4f} "
                    f"camera={losses['camera']:.4f} "
                    f"scene={losses['scene']:.4f} "
                    f"lr={lr:.2e} n_ctx={n_ctx} dt={dt:.2f}s"
                )
                if writer:
                    for k, v in losses.items():
                        writer.add_scalar(f"loss/{k}", v, iteration)
                    writer.add_scalar("lr", lr, iteration)

            if is_main and iteration > 0 and iteration % config.save_interval == 0:
                save_path = Path(config.output_dir) / f"checkpoint_{iteration:06d}.pt"
                torch.save({
                    "iteration": iteration,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": config,
                }, save_path)
                print(f"Saved checkpoint to {save_path}")

            iteration += 1

    if is_main:
        save_path = Path(config.output_dir) / "checkpoint_final.pt"
        torch.save({
            "iteration": iteration,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
        }, save_path)
        print(f"Training complete. Final checkpoint: {save_path}")

    if writer:
        writer.close()

    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train F4Splat")
    parser.add_argument("--dataset", type=str, default="re10k", choices=["re10k", "acid"])
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--max-iterations", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-images", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--two-view", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    config = F4SplatConfig()
    config.data.dataset = args.dataset
    config.data.data_root = args.data_root
    config.data.image_height = args.image_size
    config.data.image_width = args.image_size
    config.model.image_height = args.image_size
    config.model.image_width = args.image_size
    config.output_dir = args.output_dir
    config.training.max_iterations = args.max_iterations
    config.training.learning_rate = args.lr
    config.training.total_images_per_iter = args.batch_images
    config.training.two_view = args.two_view
    config.seed = args.seed
    config.mixed_precision = not args.no_amp

    if args.two_view:
        config.training.max_iterations = config.training.two_view_iterations
        config.training.multi_view_choices = [2]

    train(config)


if __name__ == "__main__":
    main()
