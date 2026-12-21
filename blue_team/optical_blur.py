"""Depth-aware optical bokeh blur operator managed by VRAMManager."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.config import get_settings
from core.vram_manager import VRAMManager, get_vram_manager

logger = logging.getLogger(__name__)


class _DepthAnythingWrapper:
    """Thin wrapper around Depth-Anything-V2-Small-hf for VRAMManager lifecycle."""

    MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, cache_dir: Path) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.processor = AutoImageProcessor.from_pretrained(
            self.MODEL_ID, cache_dir=str(cache_dir)
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.MODEL_ID, cache_dir=str(cache_dir)
        )
        self.model.eval()
        self._device = "cpu"

    def to(self, device: str) -> "_DepthAnythingWrapper":
        self.model.to(device)
        self._device = device
        return self

    def estimate_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        import torch

        h, w = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self._device)
        with torch.inference_mode():
            outputs = self.model(pixel_values=pixel_values)
            predicted_depth = outputs.predicted_depth
            interp = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )
            depth = interp.squeeze().detach().cpu().numpy().astype(np.float32)

        d_min, d_max = float(depth.min()), float(depth.max())
        if d_max - d_min > 1e-6:
            depth = (depth - d_min) / (d_max - d_min)
        else:
            depth = np.zeros((h, w), dtype=np.float32)
        return depth


def _fallback_depth_map(image_rgb: np.ndarray) -> np.ndarray:
    """Compute lightweight structural depth map without downloading weights."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap = cv2.GaussianBlur(lap, (0, 0), sigmaX=max(3.0, min(w, h) / 30.0))
    if float(lap.max()) > 1e-6:
        lap = lap / float(lap.max())

    # Vertical perspective prior: lower pixels tend to be closer than upper sky/horizon
    y_grad = np.linspace(0.15, 0.95, h, dtype=np.float32)[:, None]
    perspective = np.repeat(y_grad, w, axis=1)
    depth = 0.55 * perspective + 0.45 * lap
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    size = r * 2 + 1
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    kernel = (xx * xx + yy * yy <= r * r).astype(np.float32)
    total = float(kernel.sum())
    return kernel / total if total > 0 else np.ones((1, 1), dtype=np.float32)


def _apply_bokeh_levels(image_rgb: np.ndarray, strength: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generate soft and heavy optical bokeh layers using circular disk + Gaussian kernels."""
    base_radius = max(3, int(round(7 * strength)))
    heavy_radius = max(base_radius + 3, int(round(13 * strength)))

    soft_disk = cv2.filter2D(image_rgb, -1, _disk_kernel(base_radius), borderType=cv2.BORDER_REFLECT)
    soft_layer = cv2.GaussianBlur(soft_disk, (0, 0), sigmaX=max(1.5, base_radius * 0.45))

    heavy_disk = cv2.filter2D(image_rgb, -1, _disk_kernel(heavy_radius), borderType=cv2.BORDER_REFLECT)
    heavy_layer = cv2.GaussianBlur(heavy_disk, (0, 0), sigmaX=max(2.5, heavy_radius * 0.55))
    return soft_layer, heavy_layer


class OpticalBlurOperator:
    """Applies depth-guided optical bokeh blur over privacy masks."""

    MODEL_KEY = "depth_anything_v2"

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        vram_manager: Optional[VRAMManager] = None,
        use_fallback: bool = False,
    ) -> None:
        settings = get_settings()
        self.cache_dir = cache_dir or settings.ensure_cache_dir()
        self.use_fallback = use_fallback
        self.vram_manager = vram_manager or get_vram_manager()

        if not self.use_fallback:
            self.vram_manager.register(
                name=self.MODEL_KEY,
                stage="blue_team",
                estimated_gb=0.5,
                loader=lambda: _DepthAnythingWrapper(self.cache_dir),
                overwrite=False,
            )

    def _estimate_depth(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        if self.use_fallback:
            return _fallback_depth_map(image_rgb), "fallback_depth"
        try:
            wrapper, _ = self.vram_manager.acquire(self.MODEL_KEY)
            return wrapper.estimate_depth(image_rgb), "depth_anything_v2"
        except Exception as exc:
            logger.warning("DepthAnythingV2 unavailable (%s); falling back to structural depth.", exc)
            return _fallback_depth_map(image_rgb), "fallback_depth"

    def apply(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        strength: float = 1.0,
    ) -> Tuple[np.ndarray, str, Dict[str, Any]]:
        """Blur pixels covered by `mask` with depth-modulated bokeh transitions."""
        if mask is None or not np.any(mask > 0):
            return image_rgb.copy(), "noop", {"strength": strength, "masked_pixels": 0}

        depth, backend = self._estimate_depth(image_rgb)
        fg = mask > 0
        target_depth = float(np.median(depth[fg]))
        depth_affinity = np.exp(-((depth - target_depth) ** 2) / 0.08).astype(np.float32)

        # Feather binary mask and combine with depth affinity so transitions look optically natural
        fg_float = fg.astype(np.float32)
        feather_radius = max(3, int(round(6 * strength)))
        ksize = feather_radius * 2 + 1
        feathered = cv2.GaussianBlur(fg_float, (ksize, ksize), sigmaX=max(1.5, feather_radius * 0.5))
        # Ensure strict privacy suppression inside the core mask while keeping soft optical halo
        core_alpha = np.maximum(fg_float, feathered * (0.45 + 0.55 * depth_affinity))
        core_alpha = np.clip(core_alpha, 0.0, 1.0)[..., None]

        soft_layer, heavy_layer = _apply_bokeh_levels(image_rgb, strength=strength)
        # Stronger optical blur inside the core region, softer bokeh along depth-matched fringe
        heavy_weight = np.clip(fg_float * 0.85 + feathered * 0.15, 0.0, 1.0)[..., None]
        blurred = (
            heavy_layer.astype(np.float32) * heavy_weight
            + soft_layer.astype(np.float32) * (1.0 - heavy_weight)
        )

        out = (
            blurred * core_alpha + image_rgb.astype(np.float32) * (1.0 - core_alpha)
        )
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        meta = {
            "strength": round(float(strength), 3),
            "target_depth": round(target_depth, 4),
            "masked_pixels": int(np.count_nonzero(fg)),
        }
        return out_u8, backend, meta
