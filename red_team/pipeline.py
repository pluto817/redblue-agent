"""Dual-path Red Team attribution pipeline fusing VLM + MobileSAM + GeoCLIP."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.schemas import GeoAttribution, PrivacyFinding, RedTeamReport, RiskLevel
from red_team.geoclip_attributor import GeoCLIPAttributor
from red_team.sam_segmenter import MobileSAMSegmenter
from red_team.vlm_attacker import BaseVLMAttacker, create_vlm_attacker


def _write_image_unicode(path: Path, image: np.ndarray) -> None:
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image for {path}")
    path.write_bytes(buf.tobytes())


def _classify_risk_level(score: float) -> RiskLevel:
    if score >= 0.8:
        return RiskLevel.CRITICAL
    if score >= 0.55:
        return RiskLevel.HIGH
    if score >= 0.3:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


class RedTeamPipeline:
    """Runs semantic VLM + MobileSAM segmentation + GeoCLIP attribution and renders heatmaps."""

    def __init__(
        self,
        vlm_attacker: Optional[BaseVLMAttacker] = None,
        sam_segmenter: Optional[MobileSAMSegmenter] = None,
        geo_attributor: Optional[GeoCLIPAttributor] = None,
    ) -> None:
        self.vlm_attacker = vlm_attacker or create_vlm_attacker(role="red")
        self.sam_segmenter = sam_segmenter or MobileSAMSegmenter()
        self.geo_attributor = geo_attributor or GeoCLIPAttributor()

    def _build_semantic_heatmap(
        self,
        height: int,
        width: int,
        masks: list[np.ndarray],
        findings: list[PrivacyFinding],
    ) -> np.ndarray:
        semantic_map = np.zeros((height, width), dtype=np.float32)
        for mask, finding in zip(masks, findings):
            soft_mask = cv2.GaussianBlur(
                (mask > 0).astype(np.float32),
                (0, 0),
                sigmaX=max(3.0, min(width, height) / 60.0),
            )
            if float(soft_mask.max()) > 1e-6:
                soft_mask = soft_mask / float(soft_mask.max())
            weighted = soft_mask * float(finding.risk_score)
            semantic_map = np.maximum(semantic_map, weighted)
        return np.clip(semantic_map, 0.0, 1.0)

    def _render_artifacts(
        self,
        image_rgb: np.ndarray,
        fused_heatmap: np.ndarray,
        merged_mask: np.ndarray,
        findings: list[PrivacyFinding],
        output_dir: Path,
        image_id: str,
    ) -> Dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        h, w = image_rgb.shape[:2]

        heat_u8 = np.clip(fused_heatmap * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        overlay_bgr = cv2.addWeighted(img_bgr, 0.6, heat_bgr, 0.4, 0.0)

        for finding in findings:
            x1, y1, x2, y2 = finding.bbox.to_pixels(w, h)
            cv2.rectangle(overlay_bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)
            tag = f"{finding.category.value}:{finding.risk_score:.2f}"
            cv2.putText(
                overlay_bgr,
                tag,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        heatmap_path = output_dir / f"{image_id}_heatmap.png"
        overlay_path = output_dir / f"{image_id}_overlay.png"
        mask_path = output_dir / f"{image_id}_mask.png"

        _write_image_unicode(heatmap_path, heat_bgr)
        _write_image_unicode(overlay_path, overlay_bgr)
        _write_image_unicode(mask_path, merged_mask)

        return {
            "heatmap": str(heatmap_path),
            "overlay": str(overlay_path),
            "mask": str(mask_path),
        }

    def run(
        self,
        image: Image.Image,
        image_id: str = "sample",
        output_dir: Optional[Path] = None,
        dilation_px: int = 8,
        geo_grid_size: int = 4,
    ) -> Tuple[RedTeamReport, np.ndarray, np.ndarray]:
        """Run dual-path attribution and return (report, merged_mask, fused_heatmap)."""
        t0 = time.perf_counter()
        rgb_pil = image.convert("RGB")
        image_rgb = np.asarray(rgb_pil, dtype=np.uint8)
        h, w = image_rgb.shape[:2]

        findings, _ = self.vlm_attacker.analyze(rgb_pil)
        bboxes_px = [f.bbox.to_pixels(w, h) for f in findings]

        per_masks, merged_mask = self.sam_segmenter.segment_boxes(
            image_rgb, bboxes_px, dilation_px=dilation_px
        )
        total_pixels = float(h * w)
        for finding, m in zip(findings, per_masks):
            finding.mask_area_ratio = round(float(np.count_nonzero(m)) / total_pixels, 6)

        geo_attr, geo_heatmap = self.geo_attributor.attribute(
            rgb_pil, top_k=5, grid_size=geo_grid_size
        )

        semantic_map = self._build_semantic_heatmap(h, w, per_masks, findings)
        geo_weighted = np.clip(geo_heatmap * max(geo_attr.geo_risk_score, 0.25), 0.0, 1.0)
        fused_heatmap = np.clip(0.65 * semantic_map + 0.35 * geo_weighted, 0.0, 1.0)

        max_semantic = max((f.risk_score for f in findings), default=0.0)
        overall_risk = float(np.clip(0.7 * max_semantic + 0.3 * geo_attr.geo_risk_score, 0.0, 1.0))

        artifacts: Dict[str, str] = {}
        if output_dir is not None:
            artifacts = self._render_artifacts(
                image_rgb=image_rgb,
                fused_heatmap=fused_heatmap,
                merged_mask=merged_mask,
                findings=findings,
                output_dir=output_dir,
                image_id=image_id,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        report = RedTeamReport(
            image_id=image_id,
            image_width=w,
            image_height=h,
            findings=findings,
            geo_attribution=geo_attr,
            overall_risk_score=round(overall_risk, 4),
            risk_level=_classify_risk_level(overall_risk),
            vlm_model=self.vlm_attacker.model_name,
            sam_used=not self.sam_segmenter.use_fallback,
            geoclip_used=not self.geo_attributor.use_fallback,
            latency_ms=latency_ms,
            artifacts=artifacts,
        )
        return report, merged_mask, fused_heatmap
