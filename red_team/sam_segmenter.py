"""MobileSAM pixel-level segmentation module managed by VRAMManager."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.config import get_settings
from core.vram_manager import VRAMManager, get_vram_manager

logger = logging.getLogger(__name__)


class _MobileSAMWrapper:
    """Thin wrapper around ultralytics.SAM so VRAMManager can migrate its device."""

    def __init__(self, weights_path: Path) -> None:
        cfg_dir = weights_path.parent.resolve() / "ultralytics_cfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
        from ultralytics import SAM

        self.weights_path = weights_path
        if weights_path.exists():
            self.sam = SAM(str(weights_path))
        else:
            # Let ultralytics download the standard weights, then cache into weights_path
            self.sam = SAM(weights_path.name)
            cwd_file = Path(weights_path.name)
            if cwd_file.exists() and cwd_file.resolve() != weights_path.resolve():
                weights_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(cwd_file), str(weights_path))
        self._device = "cpu"

    def to(self, device: str) -> "_MobileSAMWrapper":
        if hasattr(self.sam, "model") and self.sam.model is not None:
            self.sam.model.to(device)
        self._device = device
        return self

    def predict_masks(
        self,
        image_rgb: np.ndarray,
        bboxes_px: List[Tuple[int, int, int, int]],
    ) -> List[np.ndarray]:
        import torch

        h, w = image_rgb.shape[:2]
        with torch.inference_mode():
            results = self.sam.predict(
                source=image_rgb,
                bboxes=bboxes_px,
                device=self._device,
                verbose=False,
            )

        masks: List[np.ndarray] = []
        if results and getattr(results[0], "masks", None) is not None and results[0].masks.data is not None:
            raw_masks = results[0].masks.data.detach().cpu().numpy()
            for idx in range(len(bboxes_px)):
                if idx < len(raw_masks):
                    mask_bin = (raw_masks[idx] > 0.5).astype(np.uint8) * 255
                    if mask_bin.shape[:2] != (h, w):
                        mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                    masks.append(mask_bin)
                else:
                    masks.append(_box_to_mask(h, w, bboxes_px[idx]))
        else:
            for box in bboxes_px:
                masks.append(_box_to_mask(h, w, box))
        return masks


def _box_to_mask(height: int, width: int, box: Tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    mask[y1:y2, x1:x2] = 255
    return mask


def _fallback_elliptical_mask(height: int, width: int, box: Tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    rx = max(1, (x2 - x1) // 2)
    ry = max(1, (y2 - y1) // 2)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


class MobileSAMSegmenter:
    """Segments VLM bounding boxes into dilated pixel-level privacy masks."""

    MODEL_KEY = "mobile_sam"

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        model_name: Optional[str] = None,
        vram_manager: Optional[VRAMManager] = None,
        use_fallback: bool = False,
    ) -> None:
        settings = get_settings()
        self.cache_dir = cache_dir or settings.ensure_cache_dir()
        self.model_name = model_name or settings.sam_model_name
        self.weights_path = self.cache_dir / self.model_name
        self.use_fallback = use_fallback
        self.vram_manager = vram_manager or get_vram_manager()

        if not self.use_fallback:
            self.vram_manager.register(
                name=self.MODEL_KEY,
                stage="red_team",
                estimated_gb=0.6,
                loader=lambda: _MobileSAMWrapper(self.weights_path),
                overwrite=False,
            )

    @staticmethod
    def dilate_mask(mask: np.ndarray, dilation_px: int) -> np.ndarray:
        """Expand a binary mask using an elliptical morphological kernel."""
        if dilation_px <= 0:
            return mask
        ksize = dilation_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.dilate(mask, kernel, iterations=1)

    def segment_boxes(
        self,
        image_rgb: np.ndarray,
        bboxes_px: List[Tuple[int, int, int, int]],
        dilation_px: int = 8,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Return per-box binary masks and merged mask (uint8 values 0 or 255)."""
        h, w = image_rgb.shape[:2]
        if not bboxes_px:
            return [], np.zeros((h, w), dtype=np.uint8)

        if self.use_fallback:
            raw_masks = [_fallback_elliptical_mask(h, w, box) for box in bboxes_px]
        else:
            wrapper, _ = self.vram_manager.acquire(self.MODEL_KEY)
            raw_masks = wrapper.predict_masks(image_rgb, bboxes_px)

        dilated_masks = [self.dilate_mask(m, dilation_px) for m in raw_masks]
        merged = np.zeros((h, w), dtype=np.uint8)
        for m in dilated_masks:
            merged = np.maximum(merged, m)
        return dilated_masks, merged
