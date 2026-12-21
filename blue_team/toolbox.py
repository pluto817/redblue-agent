"""Unified Blue Team sanitization toolbox orchestrating blur, inpaint, crop, and SSIM guard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.schemas import (
    BlueTeamReport,
    DefenseAction,
    DefenseOperationResult,
    PolicyPreset,
    PrivacyFinding,
)
from core.vram_manager import VRAMManager, get_vram_manager
from blue_team.lama_inpaint import LaMaInpainter
from blue_team.optical_blur import OpticalBlurOperator
from blue_team.quality_guard import enforce_quality_floor
from blue_team.smart_crop import SmartCropOperator


def _write_image_unicode(path: Path, image: np.ndarray) -> None:
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image for {path}")
    path.write_bytes(buf.tobytes())


def _save_compare_image(
    orig_rgb: np.ndarray,
    proc_rgb: np.ndarray,
    compare_path: Path,
) -> None:
    h, w = orig_rgb.shape[:2]
    proc_resized = proc_rgb
    if proc_rgb.shape[:2] != (h, w):
        proc_resized = cv2.resize(proc_rgb, (w, h), interpolation=cv2.INTER_AREA)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    proc_bgr = cv2.cvtColor(proc_resized, cv2.COLOR_RGB2BGR)
    divider = np.full((h, 4, 3), 255, dtype=np.uint8)
    canvas = np.hstack([orig_bgr, divider, proc_bgr])
    cv2.putText(canvas, "BEFORE", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "AFTER", (w + 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 120), 2, cv2.LINE_AA)
    _write_image_unicode(compare_path, canvas)


def _merge_masks(masks: List[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    merged = np.zeros((h, w), dtype=np.uint8)
    for m in masks:
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        merged = np.maximum(merged, (m > 0).astype(np.uint8) * 255)
    return merged


def _dilate_mask(mask: np.ndarray, extra_px: int) -> np.ndarray:
    if extra_px <= 0 or not np.any(mask > 0):
        return mask
    k = extra_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel, iterations=1)


class BlueTeamToolbox:
    """Executes policy-driven Blue Team defense operators with round escalation and SSIM guard."""

    def __init__(
        self,
        vram_manager: Optional[VRAMManager] = None,
        use_fallback: bool = False,
        optical_blur: Optional[OpticalBlurOperator] = None,
        lama_inpainter: Optional[LaMaInpainter] = None,
        smart_crop: Optional[SmartCropOperator] = None,
    ) -> None:
        self.vram_manager = vram_manager or get_vram_manager()
        self.use_fallback = use_fallback
        self.optical_blur = optical_blur or OpticalBlurOperator(
            vram_manager=self.vram_manager, use_fallback=use_fallback
        )
        self.lama_inpainter = lama_inpainter or LaMaInpainter(
            vram_manager=self.vram_manager, use_fallback=use_fallback
        )
        self.smart_crop = smart_crop or SmartCropOperator()

    def _resolve_action(
        self,
        finding: PrivacyFinding,
        policy: PolicyPreset,
        round_index: int,
    ) -> DefenseAction:
        cat_key = finding.category.value
        action = policy.category_actions.get(
            cat_key,
            policy.category_actions.get("other", DefenseAction.OPTICAL_BLUR),
        )
        # Round escalation: stubborn high-risk targets upgrade from blur to inpainting
        if round_index >= 2 and action == DefenseAction.OPTICAL_BLUR and finding.risk_score >= 0.7:
            return DefenseAction.LAMA_INPAINT
        return action

    def defend(
        self,
        image: Image.Image,
        findings: List[PrivacyFinding],
        per_masks: List[np.ndarray],
        policy: PolicyPreset,
        round_index: int = 1,
        image_id: str = "sample",
        output_dir: Optional[Path] = None,
    ) -> Tuple[Image.Image, BlueTeamReport]:
        """Apply policy-mapped operators, enforce SSIM quality floor, and emit BlueTeamReport."""
        t_total = time.perf_counter()
        orig_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = orig_rgb.shape[:2]
        work_rgb = orig_rgb.copy()

        # Ensure per_masks aligns 1:1 with findings
        aligned_masks: List[np.ndarray] = []
        for idx, f in enumerate(findings):
            if idx < len(per_masks):
                m = per_masks[idx]
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
                x1, y1, x2, y2 = f.bbox.to_pixels(w, h)
                m[y1:y2, x1:x2] = 255
            aligned_masks.append((m > 0).astype(np.uint8) * 255)

        extra_dilation = max(0, (round_index - 1) * 4)
        blur_strength = policy.blur_strength * (1.0 + 0.35 * max(0, round_index - 1))

        crop_indices: List[int] = []
        inpaint_indices: List[int] = []
        blur_indices: List[int] = []

        for idx, finding in enumerate(findings):
            action = self._resolve_action(finding, policy, round_index)
            if action == DefenseAction.SMART_CROP:
                crop_indices.append(idx)
            elif action == DefenseAction.LAMA_INPAINT:
                inpaint_indices.append(idx)
            elif action == DefenseAction.OPTICAL_BLUR:
                blur_indices.append(idx)

        operations: List[DefenseOperationResult] = []
        crop_box: Optional[Tuple[int, int, int, int]] = None

        # 1. Smart crop first (changes coordinate frame if applied)
        if crop_indices:
            t_op = time.perf_counter()
            crop_targets = [findings[i] for i in crop_indices]
            cropped_rgb, c_box, applied, meta = self.smart_crop.apply(
                work_rgb,
                crop_targets,
                min_area_ratio=policy.min_crop_area_ratio,
            )
            op_ms = round((time.perf_counter() - t_op) * 1000.0, 2)
            operations.append(
                DefenseOperationResult(
                    action=DefenseAction.SMART_CROP,
                    target_finding_ids=[findings[i].finding_id for i in crop_indices],
                    backend="saliency_edge_crop",
                    params=meta,
                    applied=applied,
                    message="Cropped edge privacy regions." if applied else "Crop unsafe; delegated to blur.",
                    latency_ms=op_ms,
                )
            )
            if applied and c_box is not None:
                x1, y1, x2, y2 = c_box
                work_rgb = cropped_rgb
                crop_box = c_box
                aligned_masks = [m[y1:y2, x1:x2] for m in aligned_masks]
            else:
                # Re-route rejected crop targets to optical blur so privacy is still protected
                blur_indices.extend(crop_indices)

        cur_h, cur_w = work_rgb.shape[:2]
        modified_masks: List[np.ndarray] = []

        # 2. LaMa local high-definition inpainting
        if inpaint_indices:
            t_op = time.perf_counter()
            inpaint_mask = _merge_masks([aligned_masks[i] for i in inpaint_indices], (cur_h, cur_w))
            inpaint_mask = _dilate_mask(inpaint_mask, extra_dilation)
            if np.any(inpaint_mask > 0):
                work_rgb, backend, meta = self.lama_inpainter.apply(
                    work_rgb,
                    inpaint_mask,
                    dilation_px=4 + extra_dilation,
                )
                # Round >= 2 escalation: gentle Gaussian soften inside inpainted mask to erase pseudo-text
                if round_index >= 2:
                    softened = cv2.GaussianBlur(work_rgb, (0, 0), sigmaX=2.2)
                    alpha = (cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), sigmaX=2.0) / 255.0)[..., None]
                    work_rgb = np.clip(work_rgb * (1.0 - alpha) + softened * alpha, 0, 255).astype(np.uint8)
                    meta = dict(meta)
                    meta["post_blur_sigma"] = 2.2
                modified_masks.append(inpaint_mask)
                applied = True
            else:
                backend, meta, applied = "noop", {"masked_pixels": 0}, False
            operations.append(
                DefenseOperationResult(
                    action=DefenseAction.LAMA_INPAINT,
                    target_finding_ids=[findings[i].finding_id for i in inpaint_indices],
                    backend=backend,
                    params=meta,
                    applied=applied,
                    message="Removed local privacy elements." if applied else "Empty mask skipped.",
                    latency_ms=round((time.perf_counter() - t_op) * 1000.0, 2),
                )
            )

        # 3. Depth-guided optical bokeh blur
        if blur_indices:
            t_op = time.perf_counter()
            blur_mask = _merge_masks([aligned_masks[i] for i in blur_indices], (cur_h, cur_w))
            blur_mask = _dilate_mask(blur_mask, extra_dilation)
            if np.any(blur_mask > 0):
                work_rgb, backend, meta = self.optical_blur.apply(
                    work_rgb,
                    blur_mask,
                    strength=blur_strength,
                )
                modified_masks.append(blur_mask)
                applied = True
            else:
                backend, meta, applied = "noop", {"masked_pixels": 0}, False
            operations.append(
                DefenseOperationResult(
                    action=DefenseAction.OPTICAL_BLUR,
                    target_finding_ids=[findings[i].finding_id for i in blur_indices],
                    backend=backend,
                    params=meta,
                    applied=applied,
                    message="Applied depth-aware optical blur." if applied else "Empty mask skipped.",
                    latency_ms=round((time.perf_counter() - t_op) * 1000.0, 2),
                )
            )

        combined_modified_mask = _merge_masks(modified_masks, (cur_h, cur_w))
        guarded_rgb, quality = enforce_quality_floor(
            original_rgb=orig_rgb,
            processed_rgb=work_rgb,
            mask=combined_modified_mask,
            min_ssim=policy.min_ssim,
            min_background_ssim=policy.min_background_ssim,
            crop_box=crop_box,
        )

        artifacts: Dict[str, str] = {}
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            sanitized_path = output_dir / f"{image_id}_sanitized_r{round_index}.png"
            compare_path = output_dir / f"{image_id}_compare_r{round_index}.png"
            _write_image_unicode(sanitized_path, cv2.cvtColor(guarded_rgb, cv2.COLOR_RGB2BGR))
            _save_compare_image(orig_rgb, guarded_rgb, compare_path)
            artifacts["sanitized"] = str(sanitized_path)
            artifacts["compare"] = str(compare_path)

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        report = BlueTeamReport(
            image_id=image_id,
            round_index=round_index,
            operations=operations,
            quality=quality,
            total_latency_ms=total_ms,
            output_width=guarded_rgb.shape[1],
            output_height=guarded_rgb.shape[0],
            artifacts=artifacts,
        )
        return Image.fromarray(guarded_rgb), report
