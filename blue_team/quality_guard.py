"""SSIM and PSNR quality floor verification and blending guard for Blue Team outputs."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from core.schemas import QualityMetrics


def _resolve_win_size(height: int, width: int) -> int:
    min_dim = min(height, width)
    win = min(7, min_dim)
    if win % 2 == 0:
        win = max(3, win - 1)
    return max(3, win)


def _safe_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    h, w = img_a.shape[:2]
    if h < 3 or w < 3:
        return 1.0 if np.array_equal(img_a, img_b) else 0.0
    win_size = _resolve_win_size(h, w)
    val = structural_similarity(
        img_a,
        img_b,
        channel_axis=2,
        data_range=255,
        win_size=win_size,
    )
    return float(np.clip(val, -1.0, 1.0))


def _safe_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    if np.array_equal(img_a, img_b):
        return 99.0
    val = peak_signal_noise_ratio(img_a, img_b, data_range=255)
    if not np.isfinite(val):
        return 99.0
    return round(float(max(0.0, val)), 4)


def _feather_mask(mask: np.ndarray, feather_px: int = 5) -> np.ndarray:
    binary = (mask > 0).astype(np.float32)
    if feather_px <= 0:
        return binary
    k = feather_px * 2 + 1
    blurred = cv2.GaussianBlur(binary, (k, k), sigmaX=max(1.0, feather_px / 2.0))
    return np.clip(np.maximum(binary, blurred), 0.0, 1.0)


def compute_quality_metrics(
    original_rgb: np.ndarray,
    processed_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    min_ssim: float = 0.80,
    min_background_ssim: float = 0.90,
) -> QualityMetrics:
    """Compute full-frame SSIM, background-only SSIM, PSNR, and area retention."""
    orig_h, orig_w = original_rgb.shape[:2]
    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        ref_rgb = original_rgb[y1:y2, x1:x2]
        area_retained = float((x2 - x1) * (y2 - y1)) / float(max(1, orig_h * orig_w))
    else:
        ref_rgb = original_rgb
        area_retained = 1.0

    if ref_rgb.shape[:2] != processed_rgb.shape[:2]:
        ref_rgb = cv2.resize(
            ref_rgb,
            (processed_rgb.shape[1], processed_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    ssim_full = round(_safe_ssim(ref_rgb, processed_rgb), 4)
    psnr = _safe_psnr(ref_rgb, processed_rgb)

    if mask is not None and mask.shape[:2] == processed_rgb.shape[:2] and np.any(mask > 0):
        fg = mask > 0
        ref_bg = ref_rgb.copy()
        proc_bg = processed_rgb.copy()
        ref_bg[fg] = 128
        proc_bg[fg] = 128
        ssim_bg = round(_safe_ssim(ref_bg, proc_bg), 4)
    else:
        ssim_bg = ssim_full

    passed = ssim_full >= min_ssim and ssim_bg >= min_background_ssim
    return QualityMetrics(
        ssim_full=ssim_full,
        ssim_background=ssim_bg,
        psnr=psnr,
        area_retained_ratio=round(float(np.clip(area_retained, 0.0, 1.0)), 4),
        passed=passed,
        fallback_applied=False,
        threshold_used=round(min_ssim, 4),
    )


def enforce_quality_floor(
    original_rgb: np.ndarray,
    processed_rgb: np.ndarray,
    mask: Optional[np.ndarray],
    min_ssim: float = 0.80,
    min_background_ssim: float = 0.90,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, QualityMetrics]:
    """Ensure sanitized output satisfies SSIM floor; restore background or blend if needed."""
    metrics = compute_quality_metrics(
        original_rgb=original_rgb,
        processed_rgb=processed_rgb,
        mask=mask,
        crop_box=crop_box,
        min_ssim=min_ssim,
        min_background_ssim=min_background_ssim,
    )
    if metrics.passed:
        return processed_rgb, metrics

    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        ref_rgb = original_rgb[y1:y2, x1:x2]
    else:
        ref_rgb = original_rgb

    if ref_rgb.shape[:2] != processed_rgb.shape[:2]:
        ref_rgb = cv2.resize(
            ref_rgb,
            (processed_rgb.shape[1], processed_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    candidate = processed_rgb.copy()
    if mask is not None and mask.shape[:2] == processed_rgb.shape[:2]:
        alpha = _feather_mask(mask, feather_px=5)[..., None]
        candidate = np.clip(
            candidate.astype(np.float32) * alpha + ref_rgb.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)
        metrics_locked = compute_quality_metrics(
            original_rgb=original_rgb,
            processed_rgb=candidate,
            mask=mask,
            crop_box=crop_box,
            min_ssim=min_ssim,
            min_background_ssim=min_background_ssim,
        )
        metrics_locked.fallback_applied = True
        if metrics_locked.passed:
            return candidate, metrics_locked
    else:
        metrics_locked = metrics

    best_img = candidate
    best_metrics = metrics_locked
    for proc_weight in (0.85, 0.70, 0.55, 0.40):
        blended = np.clip(
            candidate.astype(np.float32) * proc_weight
            + ref_rgb.astype(np.float32) * (1.0 - proc_weight),
            0,
            255,
        ).astype(np.uint8)
        m = compute_quality_metrics(
            original_rgb=original_rgb,
            processed_rgb=blended,
            mask=mask,
            crop_box=crop_box,
            min_ssim=min_ssim,
            min_background_ssim=min_background_ssim,
        )
        m.fallback_applied = True
        if m.ssim_full > best_metrics.ssim_full:
            best_img = blended
            best_metrics = m
        if m.passed:
            return blended, m

    return best_img, best_metrics
