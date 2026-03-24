"""F4Splat: Feed-Forward Predictive Densification for Feed-Forward 3D Gaussian Splatting."""

from .config import F4SplatConfig, ModelConfig
from .model.f4splat_model import F4Splat, build_model

__version__ = "0.1.0"
__all__ = ["F4Splat", "F4SplatConfig", "ModelConfig", "build_model"]
