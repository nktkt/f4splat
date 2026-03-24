"""Configuration for F4Splat."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    # Backbone
    dinov2_model: str = "dinov2_vitl14"
    backbone_dim: int = 1024
    num_attention_layers: int = 24
    num_heads: int = 16
    num_camera_tokens: int = 1
    num_register_tokens: int = 8
    camera_extra_layers: int = 4

    # Decoder
    num_levels: int = 3  # L
    decoder_features: list[int] = field(
        default_factory=lambda: [256, 256, 256]
    )
    decoder_hidden_dim: int = 256

    # Gaussian parameters
    sh_degree: int = 1  # SH degree (0=3, 1=12, 2=27, 3=48 coefficients)
    gaussian_param_dim: int = 11  # opacity(1) + rotation(4) + scale(3) + color(3)

    # Image
    patch_size: int = 14
    image_height: int = 256
    image_width: int = 256

    @property
    def sh_coeffs(self) -> int:
        return 3 * (self.sh_degree + 1) ** 2

    @property
    def num_patches_h(self) -> int:
        return self.image_height // self.patch_size

    @property
    def num_patches_w(self) -> int:
        return self.image_width // self.patch_size


@dataclass
class TrainingConfig:
    # Optimization
    learning_rate: float = 2e-4
    backbone_lr_scale: float = 0.1  # backbone LR = learning_rate * backbone_lr_scale
    weight_decay: float = 0.05
    max_iterations: int = 15000
    warmup_iterations: int = 500

    # Loss weights
    w_render: float = 1.0
    w_score: float = 1e-4
    w_camera: float = 10.0
    w_scene: float = 1e-2

    # Rendering loss
    mse_weight: float = 1.0
    lpips_weight: float = 0.05

    # Batch
    total_images_per_iter: int = 24  # Total images processed per iteration
    min_views: int = 2
    max_views: int = 24
    multi_view_choices: list[int] = field(
        default_factory=lambda: [2, 3, 4, 6, 12, 24]
    )

    # Training mode
    two_view: bool = False
    two_view_iterations: int = 18750
    two_view_batch_size: int = 128

    # Threshold sampling
    tau_min: float = 0.0
    tau_max: float = 5.0


@dataclass
class DataConfig:
    dataset: str = "re10k"  # "re10k" or "acid"
    data_root: str = "./data"
    image_height: int = 256
    image_width: int = 256
    num_workers: int = 8
    min_overlap: float = 0.1


@dataclass
class EvalConfig:
    checkpoint: str = ""
    output_dir: str = "./eval_output"
    num_views: list[int] = field(default_factory=lambda: [8, 16, 24])
    target_gaussians: Optional[int] = None


@dataclass
class F4SplatConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # Hardware
    num_gpus: int = 8
    seed: int = 42
    mixed_precision: bool = True
    output_dir: str = "./outputs"
    log_interval: int = 100
    save_interval: int = 1000
