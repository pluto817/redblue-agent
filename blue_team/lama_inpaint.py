"""LaMa local high-definition inpainting operator with OpenCV fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from core.config import get_settings
from core.vram_manager import VRAMManager, get_vram_manager

logger = logging.getLogger(__name__)


class _LaMaTorchScriptWrapper:
    """Wrapper around TorchScript `big-lama.pt` checkpoint for VRAMManager."""

    def __init__(self, weights_path: Path) -> None:
        import torch

        if not weights_path.exists():
            raise FileNotFoundError(f"LaMa TorchScript weights not found at {weights_path}")
        self.model = torch.jit.load(str(weights_path), map_location="cpu")
        self.model.eval()
        self._device = "cpu"

    def to(self, device: str) -> "_LaMaTorchScriptWrapper":
        self.model.to(device)
        self._device = device
        return self

    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch

        h, w = image_rgb.shape[:2]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8

        img_norm = image_rgb.astype(np.float32) / 255.0
        mask_bin = (mask > 0).astype(np.float32)

        if pad_h > 0 or pad_w > 0:
            img_norm = np.pad(img_norm, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            mask_bin = np.pad(mask_bin, ((0, pad_h), (0, pad_w)), mode="reflect")

        img_t = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(self._device)
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0).to(self._device)

        with torch.inference_mode():
            pred = self.model(img_t, mask_t)
            if isinstance(pred, (tuple, list)):
                pred = pred[0]

        out = pred.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        out = out[:h, :w, :]
        out_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out_u8


def _dilate_binary_mask(mask: np.ndarray, dilation_px: int) -> np.ndarray:
    binary = ((mask > 0).astype(np.uint8)) * 255
    if dilation_px <= 0:
        return binary
    ksize = dilation_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(binary, kernel, iterations=1)


def _opencv_multiscale_inpaint(image_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Multi-scale Telea + Navier-Stokes smoothing inpainting fallback."""
    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Coarse pass on downscaled canvas when image is large for better global structure fill
    if max(h, w) > 360:
        scale = 0.5
        small_w, small_h = max(32, int(w * scale)), max(32, int(h * scale))
        small_bgr = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask_u8, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        coarse_small = cv2.inpaint(small_bgr, small_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        coarse = cv2.resize(coarse_small, (w, h), interpolation=cv2.INTER_LINEAR)
        fine = cv2.inpaint(bgr, mask_u8, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
        inpainted_bgr = cv2.addWeighted(fine, 0.65, coarse, 0.35, 0.0)
    else:
        inpainted_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=4, flags=cv2.INPAINT_TELEA)

    return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)


class LaMaInpainter:
    """High-definition local object removal with LaMa TorchScript and OpenCV fallback."""

    MODEL_KEY = "lama_inpaint"

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        weights_name: str = "big-lama.pt",
        vram_manager: Optional[VRAMManager] = None,
        use_fallback: bool = False,
    ) -> None:
        settings = get_settings()
        self.cache_dir = cache_dir or settings.ensure_cache_dir()
        self.weights_path = self.cache_dir / weights_name
        self.use_fallback = use_fallback
        self.vram_manager = vram_manager or get_vram_manager()

        if not self.use_fallback:
            self.vram_manager.register(
                name=self.MODEL_KEY,
                stage="blue_team",
                estimated_gb=1.6,
                loader=lambda: _LaMaTorchScriptWrapper(self.weights_path),
                overwrite=False,
            )

    def apply(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        dilation_px: int = 4,
    ) -> Tuple[np.ndarray, str, Dict[str, Any]]:
        """Erase regions covered by `mask` while preserving 100% of background pixels."""
        if mask is None or not np.any(mask > 0):
            return image_rgb.copy(), "noop", {"dilation_px": dilation_px, "masked_pixels": 0}

        work_mask = _dilate_binary_mask(mask, dilation_px)
        backend = "opencv_telea"
        raw_inpainted: Optional[np.ndarray] = None

        if not self.use_fallback and self.weights_path.exists():
            try:
                wrapper, _ = self.vram_manager.acquire(self.MODEL_KEY)
                raw_inpainted = wrapper.inpaint(image_rgb, work_mask)
                backend = "lama_torchscript"
            except Exception as exc:
                logger.warning("LaMa TorchScript inference failed (%s); falling back to OpenCV.", exc)
                raw_inpainted = None

        if raw_inpainted is None:
            raw_inpainted = _opencv_multiscale_inpaint(image_rgb, work_mask)
            backend = "opencv_telea"

        # Feather edge (3-5px) while strictly keeping unmasked background intact
        fg = (work_mask > 0).astype(np.float32)
        soft_edge = cv2.GaussianBlur(fg, (7, 7), sigmaX=1.5)
        alpha = np.where(fg > 0.5, 1.0, soft_edge * 0.65).astype(np.float32)[..., None]

        blended = (
            raw_inpainted.astype(np.float32) * alpha
            + image_rgb.astype(np.float32) * (1.0 - alpha)
        )
        # Lock pixels completely outside the dilated+feathered boundary
        outside = alpha[..., 0] < 1e-3
        out_u8 = np.clip(blended, 0, 255).astype(np.uint8)
        out_u8[outside] = image_rgb[outside]

        meta = {
            "dilation_px": int(dilation_px),
            "masked_pixels": int(np.count_nonzero(work_mask)),
        }
        return out_u8, backend, meta
