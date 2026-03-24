"""Geometry utilities: Sim(3) alignment, camera operations, quaternion helpers."""

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Quaternion utilities
# ---------------------------------------------------------------------------

def quaternion_to_rotation_matrix(q: Tensor) -> Tensor:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix.

    Args:
        q: (..., 4) quaternions.
    Returns:
        R: (..., 3, 3) rotation matrices.
    """
    q = F.normalize(q, p=2, dim=-1)
    w, x, y, z = q.unbind(-1)

    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1)
    return R.unflatten(-1, (3, 3))


def rotation_matrix_to_quaternion(R: Tensor) -> Tensor:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z).

    Args:
        R: (..., 3, 3) rotation matrices.
    Returns:
        q: (..., 4) quaternions.
    """
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = torch.zeros(R.shape[0], 4, device=R.device, dtype=R.dtype)

    # Case 1: trace > 0
    s = torch.sqrt(torch.clamp(trace + 1, min=1e-10)) * 2
    mask = trace > 0
    q[mask, 0] = 0.25 * s[mask]
    q[mask, 1] = (R[mask, 2, 1] - R[mask, 1, 2]) / s[mask]
    q[mask, 2] = (R[mask, 0, 2] - R[mask, 2, 0]) / s[mask]
    q[mask, 3] = (R[mask, 1, 0] - R[mask, 0, 1]) / s[mask]

    # Case 2: R[0,0] is largest diagonal
    mask2 = (~mask) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s2 = torch.sqrt(torch.clamp(1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], min=1e-10)) * 2
    q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s2[mask2]
    q[mask2, 1] = 0.25 * s2[mask2]
    q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s2[mask2]
    q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s2[mask2]

    # Case 3: R[1,1] is largest diagonal
    mask3 = (~mask) & (~mask2) & (R[:, 1, 1] > R[:, 2, 2])
    s3 = torch.sqrt(torch.clamp(1 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2], min=1e-10)) * 2
    q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s3[mask3]
    q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s3[mask3]
    q[mask3, 2] = 0.25 * s3[mask3]
    q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s3[mask3]

    # Case 4: R[2,2] is largest diagonal
    mask4 = (~mask) & (~mask2) & (~mask3)
    s4 = torch.sqrt(torch.clamp(1 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1], min=1e-10)) * 2
    q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s4[mask4]
    q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s4[mask4]
    q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s4[mask4]
    q[mask4, 3] = 0.25 * s4[mask4]

    q = F.normalize(q, p=2, dim=-1)
    return q.reshape(*batch_shape, 4)


# ---------------------------------------------------------------------------
# Camera utilities
# ---------------------------------------------------------------------------

def make_intrinsic(fx: Tensor, fy: Tensor, cx: Tensor, cy: Tensor) -> Tensor:
    """Build 3x3 intrinsic matrix from parameters.

    All inputs: (...) shaped tensors.
    Returns: (..., 3, 3).
    """
    batch_shape = fx.shape
    K = torch.zeros(*batch_shape, 3, 3, device=fx.device, dtype=fx.dtype)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1.0
    return K


def compose_extrinsic(R: Tensor, t: Tensor) -> Tensor:
    """Compose 4x4 extrinsic (camera-to-world) matrix from R and t.

    Args:
        R: (..., 3, 3) rotation matrices.
        t: (..., 3) translation vectors.
    Returns:
        T: (..., 4, 4) camera-to-world matrices.
    """
    batch_shape = R.shape[:-2]
    T = torch.eye(4, device=R.device, dtype=R.dtype).expand(*batch_shape, 4, 4).clone()
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    return T


def decompose_extrinsic(T: Tensor) -> tuple[Tensor, Tensor]:
    """Decompose 4x4 extrinsic matrix into R and t.

    Args:
        T: (..., 4, 4) camera-to-world matrices.
    Returns:
        R: (..., 3, 3), t: (..., 3).
    """
    return T[..., :3, :3], T[..., :3, 3]


def unproject_pixels(depth: Tensor, K: Tensor) -> Tensor:
    """Unproject depth map to 3D points in camera coordinates.

    Args:
        depth: (B, H, W) depth maps.
        K: (B, 3, 3) intrinsic matrices.
    Returns:
        points: (B, H, W, 3) 3D points in camera coordinates.
    """
    B, H, W = depth.shape
    device = depth.device

    # Pixel grid
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=depth.dtype),
        torch.arange(W, device=device, dtype=depth.dtype),
        indexing="ij",
    )
    # Center of pixel
    x = x + 0.5
    y = y + 0.5

    # Unproject
    fx = K[:, 0, 0].view(B, 1, 1)
    fy = K[:, 1, 1].view(B, 1, 1)
    cx = K[:, 0, 2].view(B, 1, 1)
    cy = K[:, 1, 2].view(B, 1, 1)

    X = (x.unsqueeze(0) - cx) * depth / fx
    Y = (y.unsqueeze(0) - cy) * depth / fy
    Z = depth

    return torch.stack([X, Y, Z], dim=-1)


def transform_points(points: Tensor, T: Tensor) -> Tensor:
    """Transform 3D points with a 4x4 matrix.

    Args:
        points: (..., 3) points.
        T: (..., 4, 4) transformation matrix (broadcastable).
    Returns:
        transformed: (..., 3) transformed points.
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    return torch.einsum("...ij,...j->...i", R, points) + t


def project_points(points: Tensor, K: Tensor) -> Tensor:
    """Project 3D points to 2D pixel coordinates.

    Args:
        points: (B, N, 3) 3D points in camera coordinates.
        K: (B, 3, 3) intrinsic matrices.
    Returns:
        uv: (B, N, 2) pixel coordinates.
    """
    fx = K[:, 0, 0].unsqueeze(1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)

    z = points[..., 2].clamp(min=1e-6)
    u = points[..., 0] / z * fx + cx
    v = points[..., 1] / z * fy + cy
    return torch.stack([u, v], dim=-1)


# ---------------------------------------------------------------------------
# Sim(3) alignment (Section 3.3 of the paper)
# ---------------------------------------------------------------------------

def estimate_sim3(
    T_gt_n1: Tensor,
    T_gt_n2: Tensor,
    T_pred_n1: Tensor,
    T_pred_n2: Tensor,
) -> Tensor:
    """Estimate Sim(3) transformation A that maps GT coords to predicted coords.

    A maps points from the ground-truth coordinate frame to the predicted one.
    The rotation and translation anchor is the nearest context view n1.
    The scale is estimated from the relative translation between n1 and n2.

    Args:
        T_gt_n1: (B, 4, 4) GT camera-to-world for nearest context view.
        T_gt_n2: (B, 4, 4) GT camera-to-world for second nearest context view.
        T_pred_n1: (B, 4, 4) predicted camera-to-world for nearest context view.
        T_pred_n2: (B, 4, 4) predicted camera-to-world for second nearest context view.
    Returns:
        A: (B, 4, 4) Sim(3) transformation in homogeneous form (with scale baked in).
    """
    B = T_gt_n1.shape[0]
    device = T_gt_n1.device
    dtype = T_gt_n1.dtype

    R_gt_n1, t_gt_n1 = decompose_extrinsic(T_gt_n1)
    R_gt_n2, t_gt_n2 = decompose_extrinsic(T_gt_n2)
    R_pred_n1, t_pred_n1 = decompose_extrinsic(T_pred_n1)
    R_pred_n2, t_pred_n2 = decompose_extrinsic(T_pred_n2)

    # Scale: ratio of translation baselines
    baseline_pred = (t_pred_n2 - t_pred_n1).norm(dim=-1, keepdim=True).clamp(min=1e-8)
    baseline_gt = (t_gt_n2 - t_gt_n1).norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = baseline_pred / baseline_gt  # (B, 1)

    # Rotation: R_pred_n1 @ R_gt_n1^{-1}
    R_align = R_pred_n1 @ R_gt_n1.transpose(-1, -2)  # (B, 3, 3)

    # Translation: t_pred_n1 - scale * R_align @ t_gt_n1
    t_align = t_pred_n1 - scale * (R_align @ t_gt_n1.unsqueeze(-1)).squeeze(-1)

    # Build Sim(3) as 4x4 matrix: [s*R, t; 0, 1]
    A = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1).clone()
    A[:, :3, :3] = scale.unsqueeze(-1) * R_align
    A[:, :3, 3] = t_align

    return A


def align_target_pose(
    T_tgt_gt: Tensor,
    T_gt_n1: Tensor,
    T_gt_n2: Tensor,
    T_pred_n1: Tensor,
    T_pred_n2: Tensor,
) -> Tensor:
    """Align GT target pose to predicted coordinate system using Sim(3).

    Args:
        T_tgt_gt: (B, 4, 4) GT camera-to-world for target view.
        T_gt_n1, T_gt_n2: (B, 4, 4) GT poses of two nearest context views.
        T_pred_n1, T_pred_n2: (B, 4, 4) predicted poses of same context views.
    Returns:
        T_tgt_aligned: (B, 4, 4) aligned target pose.
    """
    A = estimate_sim3(T_gt_n1, T_gt_n2, T_pred_n1, T_pred_n2)
    return A @ T_tgt_gt


def align_target_intrinsic(
    f_tgt_gt: Tensor,
    f_ctx_gt: Tensor,
    f_ctx_pred: Tensor,
) -> Tensor:
    """Adjust target focal length using ratio of predicted to GT focal lengths.

    f^tgt = (f_ctx_pred / f_ctx_gt) * f_tgt_gt

    Args:
        f_tgt_gt: (B,) GT focal length of target view.
        f_ctx_gt: (B,) GT focal length of nearest context view.
        f_ctx_pred: (B,) predicted focal length of nearest context view.
    Returns:
        f_tgt: (B,) aligned target focal length.
    """
    ratio = f_ctx_pred / f_ctx_gt.clamp(min=1e-6)
    return ratio * f_tgt_gt


# ---------------------------------------------------------------------------
# Finding nearest context views to a target view
# ---------------------------------------------------------------------------

def find_nearest_context_views(
    T_ctx: Tensor,
    T_tgt: Tensor,
) -> tuple[Tensor, Tensor]:
    """Find indices of two context views nearest to the target view.

    Uses Euclidean distance between camera centers.

    Args:
        T_ctx: (B, N_ctx, 4, 4) context camera-to-world poses.
        T_tgt: (B, 4, 4) target camera-to-world pose.
    Returns:
        idx_n1: (B,) index of nearest context view.
        idx_n2: (B,) index of second nearest context view.
    """
    centers_ctx = T_ctx[:, :, :3, 3]  # (B, N_ctx, 3)
    center_tgt = T_tgt[:, :3, 3].unsqueeze(1)  # (B, 1, 3)

    dists = (centers_ctx - center_tgt).norm(dim=-1)  # (B, N_ctx)

    N_ctx = dists.shape[1]
    if N_ctx == 1:
        # Only one context view: use it for both
        idx = torch.zeros(dists.shape[0], dtype=torch.long, device=dists.device)
        return idx, idx

    # Top-2 nearest
    _, indices = dists.topk(2, dim=-1, largest=False)
    return indices[:, 0], indices[:, 1]
