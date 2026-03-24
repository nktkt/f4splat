"""Spatially Adaptive Gaussian Allocation and Budget Matching.

Implements:
  - Multi-scale allocation masks (Eq. 3 in paper)
  - Algorithm 1: Precomputing the threshold-budget lookup table
  - Algorithm 2: Finding the budget-matching threshold
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def compute_allocation_masks(
    score_maps: list[Tensor],
    tau: float | Tensor,
    num_levels: int,
) -> list[Tensor]:
    """Compute binary allocation masks for each level and view.

    Implements Eq. (3) from the paper. Gaussians are selected such that
    allocations are non-overlapping across levels.

    Args:
        score_maps: list of (L-1) densification score maps.
            score_maps[l]: (B, N_ctx, 1, H^{l+1}, W^{l+1}) for levels 0..L-2.
            (Scores indicate whether to densify from level l to l+1.)
        tau: threshold value (scalar or per-sample tensor).
        num_levels: L, total number of levels.
    Returns:
        masks: list of L binary allocation masks.
            masks[l]: (B, N_ctx, H^{l+1}, W^{l+1}) for l=0..L-1.
            Note: masks indices correspond to levels 1..L in the paper
            (i.e., masks[0] is the coarsest level l=1).
    """
    L = num_levels
    device = score_maps[0].device
    B, N_ctx = score_maps[0].shape[:2]

    # Handle scalar tau
    if isinstance(tau, (float, int)):
        tau_val = tau
    else:
        tau_val = tau

    masks = [None] * L

    # Level 0 (coarsest, l=1 in paper): always allocated
    # All regions at the coarsest level are allocated
    H1, W1 = score_maps[0].shape[-2] // 2, score_maps[0].shape[-1] // 2
    # Actually, let's compute dimensions from score_maps
    # score_maps[l] has resolution corresponding to level l+1
    # The coarsest Gaussian map has resolution H1 x W1

    # For the coarsest level (l=1 in paper, index 0 here):
    # M_{tau,i}^1 = 1_{D_i^1 < tau}
    # This means: allocate at level 1 where score < tau (i.e., don't densify further)
    # Wait, re-reading the paper more carefully:

    # Level l=1 (coarsest): M^1 = 1_{D^1 < tau}
    #   → Allocate at coarsest level where densification score is BELOW threshold
    #   → These are "simple" regions that don't need more Gaussians

    # For 1 < l < L:
    #   M^l = 1_{D^l < tau} ⊙ (1 - sum_{k=1}^{l-1} Up(M^{l-k}, 2^k))
    #   → Allocate at level l where:
    #     - Score at this level is below threshold (region doesn't need further densification)
    #     - AND the region wasn't already allocated at a coarser level

    # For l = L (finest):
    #   M^L = 1 - sum_{k=1}^{L-1} Up(M^{L-k}, 2^k)
    #   → Allocate everything that hasn't been allocated at coarser levels

    # Compute masks from coarsest to finest
    for l in range(L):
        if l == 0:
            # Coarsest level: allocate where score < tau
            score = score_maps[0].squeeze(2)  # (B, N_ctx, H, W)
            if isinstance(tau_val, Tensor):
                tau_expanded = tau_val.view(-1, 1, 1, 1)
            else:
                tau_expanded = tau_val
            masks[0] = (score < tau_expanded).float()

        elif l < L - 1:
            # Intermediate level
            score = score_maps[l].squeeze(2)  # (B, N_ctx, H_l, W_l)
            H_l, W_l = score.shape[-2:]

            if isinstance(tau_val, Tensor):
                tau_expanded = tau_val.view(-1, 1, 1, 1)
            else:
                tau_expanded = tau_val
            below_tau = (score < tau_expanded).float()

            # Compute already-allocated mask by upsampling coarser masks
            already_allocated = torch.zeros(B, N_ctx, H_l, W_l, device=device)
            for k in range(l):
                upscale_factor = 2 ** (l - k)
                upsampled = F.interpolate(
                    masks[k],
                    size=(H_l, W_l),
                    mode="nearest",
                )
                already_allocated = already_allocated + upsampled

            already_allocated = already_allocated.clamp(max=1.0)
            masks[l] = below_tau * (1.0 - already_allocated)

        else:
            # Finest level: allocate everything not yet allocated
            # Need to determine resolution of finest level
            # Finest is 2x the resolution of level L-2
            if L >= 2:
                H_prev, W_prev = masks[l - 1].shape[-2:]
                H_l, W_l = H_prev * 2, W_prev * 2
            else:
                H_l, W_l = masks[0].shape[-2:]

            already_allocated = torch.zeros(B, N_ctx, H_l, W_l, device=device)
            for k in range(l):
                upsampled = F.interpolate(
                    masks[k],
                    size=(H_l, W_l),
                    mode="nearest",
                )
                already_allocated = already_allocated + upsampled

            already_allocated = already_allocated.clamp(max=1.0)
            masks[l] = 1.0 - already_allocated

    return masks


def allocate_gaussians_batch(
    gaussian_maps: list[dict[str, Tensor]],
    depth_maps: list[Tensor],
    masks: list[Tensor],
    K: Tensor,
    T: Tensor,
    image_h: int,
    image_w: int,
) -> dict[str, Tensor]:
    """Efficiently allocate Gaussians with batch-wise processing.

    Converts multi-scale Gaussian maps + allocation masks into a flat list
    of 3D Gaussian primitives per batch element.

    Args:
        gaussian_maps: list of L dicts with parsed Gaussian params.
            Each dict has 'opacity' (BN, 1, H_l, W_l), etc.
        depth_maps: list of L depth maps (BN, 1, H_l, W_l) where BN = B*N_ctx.
        masks: list of L masks (B, N_ctx, H_l, W_l).
        K: (B, N_ctx, 3, 3) intrinsics.
        T: (B, N_ctx, 4, 4) camera-to-world.
        image_h, image_w: original image dimensions (for scaling K).
    Returns:
        dict with batched Gaussian primitives, each (B, max_N_G, dim).
        Plus 'valid_mask' (B, max_N_G) indicating valid Gaussians.
    """
    from ..utils.geometry import unproject_pixels, transform_points

    B, N_ctx = K.shape[:2]
    device = K.device
    dtype = K.dtype
    L = len(masks)

    batch_gaussians = [[] for _ in range(B)]

    for l in range(L):
        mask = masks[l]  # (B, N_ctx, H_l, W_l)
        H_l, W_l = mask.shape[-2:]

        depth_l = depth_maps[l]  # (B*N_ctx, 1, H_l, W_l)
        depth_l = depth_l.view(B, N_ctx, 1, H_l, W_l)

        g_map = gaussian_maps[l]
        opacity_l = g_map["opacity"].view(B, N_ctx, 1, H_l, W_l)
        rotation_l = g_map["rotation"].view(B, N_ctx, 4, H_l, W_l)
        scale_l = g_map["scale"].view(B, N_ctx, 3, H_l, W_l)
        sh_l = g_map["sh"].view(B, N_ctx, -1, H_l, W_l)
        sh_C = sh_l.shape[2]

        # Scale intrinsics to level resolution
        scale_h = H_l / image_h
        scale_w = W_l / image_w

        for v in range(N_ctx):
            K_v = K[:, v].clone()  # (B, 3, 3)
            K_v[:, 0, 0] *= scale_w  # fx only
            K_v[:, 1, 1] *= scale_h  # fy only
            K_v[:, 0, 2] = W_l / 2.0
            K_v[:, 1, 2] = H_l / 2.0

            T_v = T[:, v]  # (B, 4, 4)

            d_v = depth_l[:, v, 0]  # (B, H_l, W_l)
            m_v = mask[:, v]  # (B, H_l, W_l)

            # Unproject depths to camera-space 3D
            pts_cam = unproject_pixels(d_v, K_v)  # (B, H_l, W_l, 3)

            # Transform to world space
            pts_flat = pts_cam.reshape(B, -1, 3)
            pts_world = transform_points(pts_flat, T_v)  # (B, H_l*W_l, 3)
            pts_world = pts_world.reshape(B, H_l, W_l, 3)

            # For each batch element, gather selected Gaussians
            for b in range(B):
                sel = m_v[b].bool()  # (H_l, W_l)
                n_sel = sel.sum().item()
                if n_sel == 0:
                    continue

                centers = pts_world[b][sel]  # (n_sel, 3)
                opac = opacity_l[b, v].permute(1, 2, 0)[sel]  # (n_sel, 1)
                rot = rotation_l[b, v].permute(1, 2, 0)[sel]  # (n_sel, 4)
                sc = scale_l[b, v].permute(1, 2, 0)[sel]  # (n_sel, 3)
                sh = sh_l[b, v].permute(1, 2, 0)[sel]  # (n_sel, sh_C)

                batch_gaussians[b].append(
                    torch.cat([centers, opac, rot, sc, sh], dim=-1)
                )

    # Pad to uniform size across batch
    max_n = max(
        sum(g.shape[0] for g in gs) if gs else 0
        for gs in batch_gaussians
    )
    if max_n == 0:
        max_n = 1  # Avoid empty tensors

    # Total Gaussian dim: 3 + 1 + 4 + 3 + sh_C
    g_dim = 3 + 1 + 4 + 3 + gaussian_maps[0]["sh"].shape[1]

    padded = torch.zeros(B, max_n, g_dim, device=device, dtype=dtype)
    valid = torch.zeros(B, max_n, device=device, dtype=torch.bool)

    for b in range(B):
        if not batch_gaussians[b]:
            continue
        cat = torch.cat(batch_gaussians[b], dim=0)
        n = cat.shape[0]
        padded[b, :n] = cat
        valid[b, :n] = True

    return {
        "centers": padded[..., :3],
        "opacity": padded[..., 3:4],
        "rotation": padded[..., 4:8],
        "scale": padded[..., 8:11],
        "sh": padded[..., 11:],
        "valid_mask": valid,
    }


# ---------------------------------------------------------------------------
# Budget Matching (Algorithm 1 & 2 from paper)
# ---------------------------------------------------------------------------

def precompute_threshold_budget_table(
    score_maps: list[Tensor],
    num_levels: int,
) -> tuple[Tensor, Tensor]:
    """Algorithm 1: Precompute threshold-budget lookup table.

    Given predicted multi-level densification score maps, compute a sorted
    threshold list and corresponding Gaussian-count delta list.

    Args:
        score_maps: list of (L-1) score maps.
            score_maps[l]: (B, N_ctx, 1, H^{l+1}, W^{l+1}).
        num_levels: L.
    Returns:
        sorted_tau: (K,) sorted threshold values (descending).
        cumulative_N_G: (K,) cumulative Gaussian counts (ascending).
    """
    L = num_levels
    B, N_ctx = score_maps[0].shape[:2]
    device = score_maps[0].device

    # Step 1: Initialize delta_N for finest level (all 3s since each finest
    # position contributes 3 Gaussians in the paper's formulation)
    # Actually, each position contributes 1 Gaussian. The delta comes from
    # the hierarchical structure: activating a score at level l changes
    # how many Gaussians are in that spatial region across levels.

    # Simplified: for each score value, compute how many additional Gaussians
    # would be added if the threshold crosses that score value.

    # Collect all score values and their corresponding Gaussian count changes
    all_scores = []
    all_deltas = []

    for l in range(L - 1):
        scores_l = score_maps[l].squeeze(2)  # (B, N_ctx, H_l, W_l)
        H_l, W_l = scores_l.shape[-2:]

        # Flatten scores
        flat_scores = scores_l.reshape(-1)  # (B * N_ctx * H_l * W_l,)

        # Each score activation at level l prevents allocation at that position
        # at level l and instead allocates at level l+1 (finer).
        # The net change in Gaussians: 4^(L-1-l) - 1 additional Gaussians
        # (replacing 1 coarse Gaussian with 4^k finer ones)
        # For L=3, l=0: 4^2 - 1 = 15, l=1: 4^1 - 1 = 3
        delta = 4 ** (L - 1 - l) - 1
        flat_deltas = torch.full_like(flat_scores, delta)

        all_scores.append(flat_scores)
        all_deltas.append(flat_deltas)

    all_scores = torch.cat(all_scores)
    all_deltas = torch.cat(all_deltas)

    # Sort by score in descending order
    sorted_indices = torch.argsort(all_scores, descending=True)
    sorted_tau = all_scores[sorted_indices]
    sorted_deltas = all_deltas[sorted_indices]

    # Base Gaussian count: all at coarsest level
    H1 = score_maps[0].shape[-2] // 2 if L > 1 else score_maps[0].shape[-2]
    W1 = score_maps[0].shape[-1] // 2 if L > 1 else score_maps[0].shape[-1]
    # Actually, let's compute the base count from the coarsest level
    # Coarsest level (l=1 in paper): has N_ctx * H1 * W1 Gaussians
    # H1, W1 depend on the multi-scale structure
    # For simplicity, compute from score map dimensions
    if L == 3:
        # score_maps[0] is at level 1 resolution, score_maps[1] at level 2
        # Coarsest Gaussian map is at H1 x W1 where H1 = score_maps[0].shape[-2]
        # Wait, need to be more careful about the resolution mapping
        H_finest = score_maps[-1].shape[-2] * 2 if L > 1 else score_maps[0].shape[-2]
        W_finest = score_maps[-1].shape[-1] * 2 if L > 1 else score_maps[0].shape[-1]
        H1_gs = H_finest // (2 ** (L - 1))
        W1_gs = W_finest // (2 ** (L - 1))
    else:
        H1_gs = score_maps[0].shape[-2]
        W1_gs = score_maps[0].shape[-1]

    base_count = B * N_ctx * H1_gs * W1_gs

    # Cumulative Gaussian count
    cumulative_N_G = base_count + torch.cumsum(sorted_deltas, dim=0)

    return sorted_tau, cumulative_N_G


def find_budget_matching_threshold(
    sorted_tau: Tensor,
    cumulative_N_G: Tensor,
    target_N_G: int,
) -> float:
    """Algorithm 2: Find the threshold matching the target Gaussian budget.

    Uses binary search on the precomputed lookup table.

    Args:
        sorted_tau: (K,) sorted thresholds (descending).
        cumulative_N_G: (K,) cumulative Gaussian counts (ascending).
        target_N_G: target number of Gaussians.
    Returns:
        tau: threshold value that best matches the target budget.
    """
    # Binary search for the largest k such that cumulative_N_G[k] <= target_N_G
    K = cumulative_N_G.shape[0]

    # If target exceeds max, return smallest threshold (allocate everything)
    if target_N_G >= cumulative_N_G[-1].item():
        return sorted_tau[-1].item()

    # If target is below min (base count), return very large threshold
    if K == 0 or target_N_G <= cumulative_N_G[0].item():
        return float("inf")

    # Binary search
    lo, hi = 0, K - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cumulative_N_G[mid].item() <= target_N_G:
            lo = mid
        else:
            hi = mid - 1

    return sorted_tau[lo].item()


def compute_threshold_for_budget(
    score_maps: list[Tensor],
    num_levels: int,
    target_N_G: int,
) -> float:
    """Convenience function: compute threshold for a target Gaussian budget.

    Args:
        score_maps: list of (L-1) densification score maps.
        num_levels: L.
        target_N_G: desired number of Gaussians.
    Returns:
        tau: threshold value.
    """
    sorted_tau, cumulative_N_G = precompute_threshold_budget_table(
        score_maps, num_levels
    )
    return find_budget_matching_threshold(sorted_tau, cumulative_N_G, target_N_G)


def sample_random_threshold(tau_min: float = 0.0, tau_max: float = 5.0) -> float:
    """Sample a random threshold τ for training.

    During training, τ is randomly sampled so the model learns to produce
    Gaussian representations of varying sizes.
    """
    return torch.empty(1).uniform_(tau_min, tau_max).item()
