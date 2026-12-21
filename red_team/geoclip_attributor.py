"""GeoCLIP geographic privacy attribution and occlusion-sensitivity heatmap."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.config import get_settings
from core.schemas import GeoAttribution, GeoPrediction
from core.vram_manager import VRAMManager, get_vram_manager

logger = logging.getLogger(__name__)


class _GeoCLIPWrapper:
    """Wrapper around GeoCLIP model supporting device migration and batch queries."""

    def __init__(self, cache_dir: Path) -> None:
        from geoclip import GeoCLIP

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = GeoCLIP(from_pretrained=True)
        self.model.eval()
        self._device = "cpu"

    def to(self, device: str) -> "_GeoCLIPWrapper":
        self.model.to(device)
        self._device = device
        return self

    def predict_pil(self, image: Image.Image, top_k: int = 5) -> Tuple[List[Tuple[float, float]], List[float]]:
        """Run GeoCLIP prediction on an in-memory PIL image."""
        import torch

        rgb = image.convert("RGB")
        with torch.inference_mode():
            # GeoCLIP's image_encoder accepts PIL images via preprocess_image
            img_tensor = self.model.image_encoder.preprocess_image(rgb).to(self._device)
            if img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(0)
            gps_gallery = self.model.gps_gallery.to(self._device)
            logits_per_image = self.model.forward(img_tensor, gps_gallery)
            probs = logits_per_image.softmax(dim=-1).squeeze(0)
            top_probs, top_indices = torch.topk(probs, k=min(top_k, probs.numel()))
            coords = gps_gallery[top_indices].detach().cpu().tolist()
            prob_list = top_probs.detach().cpu().tolist()

        return [(float(lat), float(lon)) for lat, lon in coords], [float(p) for p in prob_list]


def _compute_geo_risk(probs: List[float]) -> Tuple[float, float]:
    """Derive normalized concentration risk score [0, 1] and Shannon entropy from top-K probs."""
    if not probs:
        return 0.0, 0.0
    arr = np.asarray(probs, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0:
        return 0.0, 0.0
    norm = arr / total
    entropy = float(-np.sum(norm * np.log(np.clip(norm, 1e-12, 1.0))))
    max_entropy = math.log(max(len(norm), 2))
    concentration = 1.0 - min(1.0, entropy / max_entropy)
    top1_strength = min(1.0, float(arr[0]) * 5.0)
    risk = float(np.clip(0.55 * concentration + 0.45 * top1_strength, 0.0, 1.0))
    return risk, entropy


def _fallback_geo_predict(image: Image.Image, top_k: int, grid_size: int) -> Tuple[GeoAttribution, np.ndarray]:
    """Deterministic CPU fallback for unit tests without downloading GeoCLIP weights."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    heatmap = cv2.GaussianBlur(grad_mag, (0, 0), sigmaX=max(3.0, min(w, h) / 24.0))
    if float(heatmap.max()) > 1e-6:
        heatmap = heatmap / float(heatmap.max())
    else:
        heatmap = np.zeros((h, w), dtype=np.float32)

    base_probs = [0.42, 0.24, 0.16, 0.10, 0.08][:top_k]
    preds = [
        GeoPrediction(
            latitude=round(31.23 + idx * 0.05, 4),
            longitude=round(121.47 + idx * 0.05, 4),
            probability=p,
        )
        for idx, p in enumerate(base_probs)
    ]
    raw_risk, entropy = _compute_geo_risk(base_probs)
    mean_grad = float(grad_mag.mean())
    # Modulate fallback geo risk by structural edge energy so sanitized/blurred images show lower risk
    energy_factor = float(np.clip(0.30 + 4.0 * mean_grad, 0.25, 1.0))
    risk_score = round(float(np.clip(raw_risk * energy_factor, 0.0, 1.0)), 4)
    return (
        GeoAttribution(
            top_predictions=preds,
            geo_risk_score=risk_score,
            entropy=entropy,
            summary="Fallback geographic sensitivity map derived from structural edge density.",
        ),
        heatmap.astype(np.float32),
    )


class GeoCLIPAttributor:
    """Predicts Top-K geolocation risk and generates occlusion-sensitivity heatmaps."""

    MODEL_KEY = "geoclip"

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
                stage="red_team",
                estimated_gb=1.4,
                loader=lambda: _GeoCLIPWrapper(self.cache_dir),
                overwrite=False,
            )

    def attribute(
        self,
        image: Image.Image,
        top_k: int = 5,
        grid_size: int = 4,
    ) -> Tuple[GeoAttribution, np.ndarray]:
        """Compute Top-K geographic predictions and normalized [0, 1] heatmap (H, W)."""
        if self.use_fallback:
            return _fallback_geo_predict(image, top_k=top_k, grid_size=grid_size)

        wrapper, _ = self.vram_manager.acquire(self.MODEL_KEY)
        rgb_pil = image.convert("RGB")
        w, h = rgb_pil.size
        coords, probs = wrapper.predict_pil(rgb_pil, top_k=top_k)

        predictions = [
            GeoPrediction(latitude=lat, longitude=lon, probability=min(1.0, max(0.0, prob)))
            for (lat, lon), prob in zip(coords, probs)
        ]
        risk_score, entropy = _compute_geo_risk(probs)
        baseline_prob = probs[0] if probs else 0.0

        # Occlusion sensitivity grid
        rgb_arr = np.asarray(rgb_pil, dtype=np.uint8)
        mean_color = rgb_arr.mean(axis=(0, 1)).astype(np.uint8)
        grid_scores = np.zeros((grid_size, grid_size), dtype=np.float32)

        for gy_idx in range(grid_size):
            y1 = int(gy_idx * h / grid_size)
            y2 = int((gy_idx + 1) * h / grid_size)
            for gx_idx in range(grid_size):
                x1 = int(gx_idx * w / grid_size)
                x2 = int((gx_idx + 1) * w / grid_size)
                occluded = rgb_arr.copy()
                occluded[y1:y2, x1:x2] = mean_color
                _, occ_probs = wrapper.predict_pil(Image.fromarray(occluded), top_k=1)
                occ_top = occ_probs[0] if occ_probs else 0.0
                drop = max(0.0, baseline_prob - occ_top)
                grid_scores[gy_idx, gx_idx] = drop

        if float(grid_scores.max()) > 1e-8:
            grid_scores = grid_scores / float(grid_scores.max())
        heatmap = cv2.resize(grid_scores, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0.0, 1.0)
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=max(3.0, min(w, h) / 20.0))
        if float(heatmap.max()) > 1e-8:
            heatmap = heatmap / float(heatmap.max())

        top_loc = predictions[0] if predictions else None
        summary = (
            f"Top-1 predicted ({top_loc.latitude:.2f}, {top_loc.longitude:.2f}) "
            f"with prob={top_loc.probability:.3f}, geo_risk={risk_score:.2f}."
            if top_loc
            else "No geolocation prediction available."
        )
        return (
            GeoAttribution(
                top_predictions=predictions,
                geo_risk_score=risk_score,
                entropy=entropy,
                summary=summary,
            ),
            heatmap.astype(np.float32),
        )
