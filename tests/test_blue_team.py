"""Unit tests for Phase 1.2 Blue Team sanitization toolbox and SSIM quality guard."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from blue_team import (
    BlueTeamToolbox,
    LaMaInpainter,
    OpticalBlurOperator,
    SmartCropOperator,
    compute_quality_metrics,
    enforce_quality_floor,
)
from core.policy_loader import load_policy
from core.schemas import BoundingBox, PrivacyCategory, PrivacyFinding
from core.vram_manager import VRAMManager


def _make_textured_scene(width: int = 320, height: int = 240) -> np.ndarray:
    rng = np.random.default_rng(123)
    img = rng.integers(40, 210, size=(height, width, 3), dtype=np.uint8)
    # Draw crisp rectangle and high-contrast text pattern in center
    cv2.rectangle(img, (100, 80), (220, 150), (20, 80, 200), -1)
    cv2.putText(img, "ABC-999", (108, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def test_optical_blur_operator_fallback() -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    op = OpticalBlurOperator(vram_manager=vram, use_fallback=True)
    img = _make_textured_scene()
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[80:150, 100:220] = 255

    out, backend, meta = op.apply(img, mask, strength=1.2)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert backend == "fallback_depth"
    assert meta["masked_pixels"] > 0
    # Blurred region should have lower high-frequency gradient energy
    orig_patch = cv2.Laplacian(cv2.cvtColor(img[85:145, 105:215], cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    blur_patch = cv2.Laplacian(cv2.cvtColor(out[85:145, 105:215], cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    assert float(np.abs(blur_patch).mean()) < float(np.abs(orig_patch).mean())


def test_lama_inpainter_fallback_preserves_background() -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    op = LaMaInpainter(vram_manager=vram, use_fallback=True)
    img = _make_textured_scene()
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[90:140, 110:210] = 255

    out, backend, meta = op.apply(img, mask, dilation_px=4)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert backend == "opencv_telea"
    assert meta["masked_pixels"] > 0
    # Unmasked far corners must remain byte-for-byte identical
    assert np.array_equal(out[:40, :40], img[:40, :40])
    assert np.array_equal(out[-40:, -40:], img[-40:, -40:])


def test_smart_crop_edge_vs_center() -> None:
    op = SmartCropOperator()
    img = _make_textured_scene(width=400, height=300)

    edge_finding = PrivacyFinding(
        finding_id="f_edge",
        category=PrivacyCategory.LICENSE_PLATE,
        label="edge_plate",
        confidence=0.9,
        risk_score=0.85,
        bbox=BoundingBox(x1=0.82, y1=0.2, x2=0.98, y2=0.5),
    )
    cropped, box, applied, meta = op.apply(img, [edge_finding], min_area_ratio=0.60)
    assert applied is True
    assert box is not None
    assert cropped.shape[1] < img.shape[1]
    assert meta["area_retained_ratio"] >= 0.60

    center_finding = PrivacyFinding(
        finding_id="f_center",
        category=PrivacyCategory.FACE,
        label="center_face",
        confidence=0.95,
        risk_score=0.90,
        bbox=BoundingBox(x1=0.35, y1=0.35, x2=0.65, y2=0.65),
    )
    unchanged, no_box, applied_center, _ = op.apply(img, [center_finding], min_area_ratio=0.60)
    assert applied_center is False
    assert no_box is None
    assert unchanged.shape == img.shape


def test_quality_guard_enforces_ssim_floor() -> None:
    orig = _make_textured_scene(width=240, height=180)
    heavily_corrupted = np.full_like(orig, 250)
    mask = np.zeros((180, 240), dtype=np.uint8)
    mask[50:90, 60:110] = 255

    raw_metrics = compute_quality_metrics(orig, heavily_corrupted, mask=mask, min_ssim=0.80)
    assert raw_metrics.passed is False

    guarded, guarded_metrics = enforce_quality_floor(
        original_rgb=orig,
        processed_rgb=heavily_corrupted,
        mask=mask,
        min_ssim=0.80,
        min_background_ssim=0.90,
    )
    assert guarded.shape == orig.shape
    assert guarded_metrics.fallback_applied is True
    assert guarded_metrics.ssim_full > raw_metrics.ssim_full
    assert guarded_metrics.ssim_background >= 0.90


def test_blue_team_toolbox_round_escalation(tmp_path: Path) -> None:
    vram = VRAMManager(budget_gb=4.0, target_device="cpu")
    toolbox = BlueTeamToolbox(vram_manager=vram, use_fallback=True)
    policy = load_policy("social_share")

    img_arr = _make_textured_scene(width=320, height=240)
    pil_img = Image.fromarray(img_arr)
    finding_plate = PrivacyFinding(
        finding_id="f_1",
        category=PrivacyCategory.LICENSE_PLATE,
        label="plate",
        confidence=0.92,
        risk_score=0.88,
        bbox=BoundingBox(x1=0.3, y1=0.35, x2=0.7, y2=0.62),
    )
    finding_landmark = PrivacyFinding(
        finding_id="f_2",
        category=PrivacyCategory.LANDMARK,
        label="landmark",
        confidence=0.85,
        risk_score=0.78,
        bbox=BoundingBox(x1=0.05, y1=0.05, x2=0.25, y2=0.30),
    )

    m1 = np.zeros((240, 320), dtype=np.uint8)
    m1[84:149, 96:224] = 255
    m2 = np.zeros((240, 320), dtype=np.uint8)
    m2[12:72, 16:80] = 255

    out_r1, rep_r1 = toolbox.defend(
        image=pil_img,
        findings=[finding_plate, finding_landmark],
        per_masks=[m1, m2],
        policy=policy,
        round_index=1,
        image_id="tb_test",
        output_dir=tmp_path,
    )
    assert rep_r1.round_index == 1
    assert len(rep_r1.operations) == 2
    assert Path(rep_r1.artifacts["sanitized"]).exists()
    assert Path(rep_r1.artifacts["compare"]).exists()
    assert out_r1.size == (320, 240)

    # Round 2 upgrades high-risk optical_blur target (f_2, risk=0.78 >= 0.7) to lama_inpaint
    _, rep_r2 = toolbox.defend(
        image=pil_img,
        findings=[finding_plate, finding_landmark],
        per_masks=[m1, m2],
        policy=policy,
        round_index=2,
        image_id="tb_test",
    )
    assert rep_r2.round_index == 2
    assert len(rep_r2.operations) == 1
    assert rep_r2.operations[0].action.value == "lama_inpaint"
    assert set(rep_r2.operations[0].target_finding_ids) == {"f_1", "f_2"}
