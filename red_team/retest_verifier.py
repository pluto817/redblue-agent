"""Heterogeneous VLM + GeoCLIP retest verifier for closed-loop adversarial verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.schemas import BoundingBox, PrivacyCategory, PrivacyFinding, RedTeamReport, RiskLevel
from red_team.geoclip_attributor import GeoCLIPAttributor
from red_team.pipeline import RedTeamPipeline, _classify_risk_level
from red_team.sam_segmenter import MobileSAMSegmenter
from red_team.vlm_attacker import BaseVLMAttacker, OpenAICompatibleVLMAttacker, create_vlm_attacker

_GENERIC_BG_LABELS = {
    "house", "houses", "residential area", "residential", "neighborhood", "neighbourhood",
    "building", "buildings", "street", "road", "car", "cars", "vehicle", "vehicles",
    "tree", "trees", "sky", "sidewalk", "pavement", "background", "wall", "fence", "window",
}
_SPECIFIC_SIGN_KEYWORDS = ("sign", "plaque", "board", "name", "logo", "number", "church", "shop", "store", "plate")


def _bbox_area(b: BoundingBox) -> float:
    return max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 1e-9 else 0.0


def filter_and_calibrate_retest_findings(
    findings: List[PrivacyFinding],
    sanitized_rgb: np.ndarray,
    original_rgb: Optional[np.ndarray] = None,
    previous_findings: Optional[List[PrivacyFinding]] = None,
    calibrate_pixels: bool = True,
) -> List[PrivacyFinding]:
    """Drop hallucinated generic background boxes and calibrate risk by pixel-level residual sharpness."""
    h, w = sanitized_rgb.shape[:2]
    orig_same_shape = original_rgb is not None and original_rgb.shape[:2] == (h, w)
    prev_list = previous_findings or []
    kept: List[PrivacyFinding] = []

    for f in findings:
        area = _bbox_area(f.bbox)
        label_norm = f.label.strip().lower()
        # Reject huge hallucinated regions or generic non-identifying background labels
        if area > 0.35:
            continue
        if label_norm in _GENERIC_BG_LABELS:
            continue
        if f.category == PrivacyCategory.LANDMARK and area > 0.16 and not any(
            kw in label_norm for kw in _SPECIFIC_SIGN_KEYWORDS
        ):
            continue

        calibrated = f
        if calibrate_pixels and orig_same_shape and original_rgb is not None and prev_list:
            # Check if this finding overlaps an already-sanitized target whose sharp detail vanished
            max_iou = max((_bbox_iou(f.bbox, p.bbox) for p in prev_list), default=0.0)
            if max_iou >= 0.25:
                x1, y1, x2, y2 = f.bbox.to_pixels(w, h)
                ref_sharp = AdaptiveMockRetestAttacker._laplacian_energy(original_rgb[y1:y2, x1:x2])
                cur_sharp = AdaptiveMockRetestAttacker._laplacian_energy(sanitized_rgb[y1:y2, x1:x2])
                if ref_sharp >= 8.0:
                    retention = min(1.0, cur_sharp / ref_sharp)
                    if retention < 0.38:
                        new_risk = round(float(np.clip(f.risk_score * (0.15 + 1.1 * retention), 0.05, 0.95)), 4)
                        if new_risk < 0.22:
                            continue
                        calibrated = f.model_copy(
                            update={
                                "risk_score": new_risk,
                                "reason": f"{f.reason} [calibrated: sharpness_retention={retention:.2f}]".strip(),
                            }
                        )
        kept.append(calibrated)
    return kept


class AdaptiveMockRetestAttacker(BaseVLMAttacker):
    """Visual-aware offline mock retester that measures residual detail in sanitized regions."""

    def __init__(self, model_name: str = "mock-retest-vlm-v1") -> None:
        self.model_name = model_name
        self._reference_findings: List[PrivacyFinding] = []
        self._reference_shape: Optional[Tuple[int, int]] = None
        self._reference_sharpness: List[float] = []

    def set_reference(
        self,
        original_image: Image.Image,
        previous_findings: List[PrivacyFinding],
    ) -> None:
        """Register the pre-defense image and findings so retest measures true degradation."""
        rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        self._reference_shape = (h, w)
        self._reference_findings = list(previous_findings)
        self._reference_sharpness = []
        for f in previous_findings:
            x1, y1, x2, y2 = f.bbox.to_pixels(w, h)
            patch = rgb[y1:y2, x1:x2]
            self._reference_sharpness.append(self._laplacian_energy(patch))

    @staticmethod
    def _laplacian_energy(patch_rgb: np.ndarray) -> float:
        if patch_rgb.size == 0 or min(patch_rgb.shape[:2]) < 3:
            return 0.0
        gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        return float(np.mean(np.abs(lap)))

    def analyze(self, image: Image.Image) -> Tuple[List[PrivacyFinding], str]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]

        if not self._reference_findings:
            # No reference context; return conservative low-detail findings
            raw_json = json.dumps({"findings": []})
            return [], raw_json

        # If smart crop significantly shrank dimensions, edge targets may have been cropped out
        ref_h, ref_w = self._reference_shape or (h, w)
        cropped = (h < ref_h * 0.96) or (w < ref_w * 0.96)

        residual_findings: List[PrivacyFinding] = []
        for idx, prev in enumerate(self._reference_findings):
            if cropped and (prev.bbox.x1 < 0.08 or prev.bbox.x2 > 0.92 or prev.bbox.y1 < 0.08 or prev.bbox.y2 > 0.92):
                # Edge cue likely cropped away
                continue

            x1, y1, x2, y2 = prev.bbox.to_pixels(w, h)
            patch = rgb[y1:y2, x1:x2]
            cur_sharp = self._laplacian_energy(patch)
            ref_sharp = self._reference_sharpness[idx] if idx < len(self._reference_sharpness) else cur_sharp

            if ref_sharp > 1e-4:
                retention = min(1.0, cur_sharp / ref_sharp)
            else:
                retention = 0.2

            # High retention means region was barely sanitized; strong blur/inpaint drops sharpness sharply
            residual_risk = round(float(np.clip(prev.risk_score * (0.12 + 0.78 * retention), 0.02, 0.95)), 4)
            if residual_risk < 0.14:
                continue

            residual_findings.append(
                PrivacyFinding(
                    finding_id=f"rt_{idx + 1}",
                    category=prev.category,
                    label=prev.label,
                    confidence=round(float(np.clip(prev.confidence * (0.3 + 0.65 * retention), 0.1, 0.98)), 4),
                    risk_score=residual_risk,
                    bbox=BoundingBox(
                        x1=prev.bbox.x1,
                        y1=prev.bbox.y1,
                        x2=prev.bbox.x2,
                        y2=prev.bbox.y2,
                    ),
                    reason=f"Retest residual detail ratio={retention:.2f} after defense.",
                )
            )

        raw_json = json.dumps(
            {"findings": [f.model_dump(mode="json") for f in residual_findings]},
            ensure_ascii=False,
        )
        return residual_findings, raw_json


class HeterogeneousRetester:
    """Runs an independent heterogeneous VLM + GeoCLIP check on sanitized outputs."""

    def __init__(
        self,
        retest_vlm: Optional[BaseVLMAttacker] = None,
        sam_segmenter: Optional[MobileSAMSegmenter] = None,
        geo_attributor: Optional[GeoCLIPAttributor] = None,
        force_mock: bool = False,
    ) -> None:
        if retest_vlm is not None:
            self.retest_vlm = retest_vlm
        else:
            attacker = create_vlm_attacker(role="retest", force_mock=force_mock)
            if attacker.model_name.startswith("mock-"):
                self.retest_vlm = AdaptiveMockRetestAttacker(model_name=attacker.model_name)
            else:
                self.retest_vlm = attacker

        self.sam_segmenter = sam_segmenter or MobileSAMSegmenter()
        self.geo_attributor = geo_attributor or GeoCLIPAttributor()

    def retest(
        self,
        sanitized_image: Image.Image,
        original_image: Optional[Image.Image] = None,
        previous_findings: Optional[List[PrivacyFinding]] = None,
        image_id: str = "sample",
        round_index: int = 1,
        output_dir: Optional[Path] = None,
        dilation_px: int = 6,
        enable_anti_hallucination: bool = True,
    ) -> Tuple[RedTeamReport, np.ndarray, np.ndarray]:
        """Re-audit the sanitized image and emit a standard RedTeamReport."""
        if isinstance(self.retest_vlm, AdaptiveMockRetestAttacker) and original_image is not None:
            self.retest_vlm.set_reference(original_image, previous_findings or [])

        t0 = time.perf_counter()
        rgb_pil = sanitized_image.convert("RGB")
        image_rgb = np.asarray(rgb_pil, dtype=np.uint8)
        h, w = image_rgb.shape[:2]

        findings, _ = self.retest_vlm.analyze(rgb_pil)
        if enable_anti_hallucination:
            orig_rgb = (
                np.asarray(original_image.convert("RGB"), dtype=np.uint8)
                if original_image is not None
                else None
            )
            findings = filter_and_calibrate_retest_findings(
                findings=findings,
                sanitized_rgb=image_rgb,
                original_rgb=orig_rgb,
                previous_findings=previous_findings,
                calibrate_pixels=isinstance(self.retest_vlm, OpenAICompatibleVLMAttacker),
            )
        bboxes_px = [f.bbox.to_pixels(w, h) for f in findings]
        per_masks, merged_mask = self.sam_segmenter.segment_boxes(
            image_rgb, bboxes_px, dilation_px=dilation_px
        )
        total_pixels = float(max(1, h * w))
        for finding, m in zip(findings, per_masks):
            finding.mask_area_ratio = round(float(np.count_nonzero(m)) / total_pixels, 6)

        geo_attr, geo_heatmap = self.geo_attributor.attribute(rgb_pil, top_k=5, grid_size=4)

        helper = RedTeamPipeline(
            vlm_attacker=self.retest_vlm,
            sam_segmenter=self.sam_segmenter,
            geo_attributor=self.geo_attributor,
        )
        semantic_map = helper._build_semantic_heatmap(h, w, per_masks, findings)
        geo_weighted = np.clip(geo_heatmap * max(geo_attr.geo_risk_score, 0.25), 0.0, 1.0)
        fused_heatmap = np.clip(0.65 * semantic_map + 0.35 * geo_weighted, 0.0, 1.0)

        max_semantic = max((f.risk_score for f in findings), default=0.0)
        overall_risk = float(np.clip(0.7 * max_semantic + 0.3 * geo_attr.geo_risk_score, 0.0, 1.0))

        artifacts: Dict[str, str] = {}
        if output_dir is not None:
            artifacts = helper._render_artifacts(
                image_rgb=image_rgb,
                fused_heatmap=fused_heatmap,
                merged_mask=merged_mask,
                findings=findings,
                output_dir=output_dir,
                image_id=f"{image_id}_retest_r{round_index}",
            )

        report = RedTeamReport(
            image_id=image_id,
            image_width=w,
            image_height=h,
            findings=findings,
            geo_attribution=geo_attr,
            overall_risk_score=round(overall_risk, 4),
            risk_level=_classify_risk_level(overall_risk),
            vlm_model=self.retest_vlm.model_name,
            sam_used=not self.sam_segmenter.use_fallback,
            geoclip_used=not self.geo_attributor.use_fallback,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            artifacts=artifacts,
        )
        return report, merged_mask, fused_heatmap
