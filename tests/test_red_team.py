"""Unit tests for Phase 1.1 Red Team dual-path attribution modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from core.config import Settings
from core.schemas import PrivacyCategory, RiskLevel
from core.vram_manager import VRAMManager
from red_team.geoclip_attributor import GeoCLIPAttributor
from red_team.pipeline import RedTeamPipeline
from red_team.sam_segmenter import MobileSAMSegmenter
from red_team.vlm_attacker import MockVLMAttacker, create_vlm_attacker, parse_vlm_findings


def test_parse_vlm_findings_handles_fences_and_1000_scale() -> None:
    raw = """Here is the audit result:
    ```json
    {
      "findings": [
        {
          "category": "plate",
          "label": "car plate",
          "confidence": 0.92,
          "risk_score": 0.88,
          "bbox_2d": [200, 500, 400, 600],
          "reason": "Visible license plate"
        },
        {
          "category": "unknown_type",
          "label": "bad box",
          "bbox_2d": [600, 500, 400, 600]
        }
      ]
    }
    ```
    """
    findings = parse_vlm_findings(raw)
    assert len(findings) == 1
    assert findings[0].category == PrivacyCategory.LICENSE_PLATE
    assert findings[0].bbox.x1 == 0.2
    assert findings[0].bbox.y2 == 0.6


def test_create_vlm_attacker_falls_back_to_mock() -> None:
    cfg = Settings(vlm_use_mock=False, red_vlm_api_key="your_dashscope_api_key_here")
    attacker = create_vlm_attacker(settings=cfg, role="red")
    assert isinstance(attacker, MockVLMAttacker)


def test_sam_segmenter_fallback_dilation_and_merge() -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    seg = MobileSAMSegmenter(vram_manager=vram, use_fallback=True)
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    boxes = [(50, 50, 100, 100), (150, 80, 220, 140)]

    per_masks, merged = seg.segment_boxes(img, boxes, dilation_px=6)
    assert len(per_masks) == 2
    assert merged.shape == (200, 300)
    assert merged.dtype == np.uint8
    assert set(np.unique(merged)).issubset({0, 255})
    assert np.count_nonzero(merged) > np.count_nonzero(per_masks[0])


def test_geoclip_attributor_fallback_outputs_valid_heatmap() -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    geo = GeoCLIPAttributor(vram_manager=vram, use_fallback=True)
    arr = np.random.default_rng(42).integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    img = Image.fromarray(arr)

    attr, heatmap = geo.attribute(img, top_k=3, grid_size=4)
    assert len(attr.top_predictions) == 3
    assert 0.0 <= attr.geo_risk_score <= 1.0
    assert heatmap.shape == (240, 320)
    assert heatmap.dtype == np.float32
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0


def test_red_team_pipeline_end_to_end_fallback(tmp_path: Path) -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    pipeline = RedTeamPipeline(
        vlm_attacker=MockVLMAttacker(),
        sam_segmenter=MobileSAMSegmenter(vram_manager=vram, use_fallback=True),
        geo_attributor=GeoCLIPAttributor(vram_manager=vram, use_fallback=True),
    )
    img = Image.new("RGB", (320, 240), color=(110, 140, 180))
    report, mask, heatmap = pipeline.run(img, image_id="unit_01", output_dir=tmp_path)

    assert report.image_id == "unit_01"
    assert len(report.findings) == 2
    assert report.risk_level in set(RiskLevel)
    assert mask.shape == (240, 320)
    assert heatmap.shape == (240, 320)
    assert Path(report.artifacts["heatmap"]).exists()
    assert Path(report.artifacts["overlay"]).exists()
    assert Path(report.artifacts["mask"]).exists()
