"""Unified Pydantic schemas for red-blue adversarial privacy attribution."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class RiskLevel(str, Enum):
    """Overall privacy leakage risk classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PrivacyCategory(str, Enum):
    """Supported visual privacy risk categories."""

    FACE = "face"
    LICENSE_PLATE = "license_plate"
    HOUSE_NUMBER = "house_number"
    BADGE_ID = "badge_id"
    LANDMARK = "landmark"
    DOCUMENT_TEXT = "document_text"
    SCREEN_INFO = "screen_info"
    REFLECTION = "reflection"
    OTHER = "other"


class BoundingBox(BaseModel):
    """Normalized [0.0, 1.0] bounding box in (x1, y1, x2, y2) format."""

    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> "BoundingBox":
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError(
                f"Invalid bounding box coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert normalized box to clamped integer pixel coordinates."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({width}, {height})")
        px1 = max(0, min(width - 2, int(round(self.x1 * width))))
        py1 = max(0, min(height - 2, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2


class PrivacyFinding(BaseModel):
    """Single semantic privacy risk detected by the Red Team VLM."""

    finding_id: str
    category: PrivacyCategory = PrivacyCategory.OTHER
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    reason: str = ""
    mask_area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class GeoPrediction(BaseModel):
    """Single geographic prediction emitted by GeoCLIP."""

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    probability: float = Field(..., ge=0.0, le=1.0)


class GeoAttribution(BaseModel):
    """Aggregated geographic leakage attribution summary."""

    top_predictions: List[GeoPrediction] = Field(default_factory=list)
    geo_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    entropy: float = Field(default=0.0, ge=0.0)
    summary: str = ""


class RedTeamReport(BaseModel):
    """Full dual-path Red Team attribution report for an image."""

    image_id: str
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    findings: List[PrivacyFinding] = Field(default_factory=list)
    geo_attribution: GeoAttribution
    overall_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    vlm_model: str
    sam_used: bool = False
    geoclip_used: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    artifacts: Dict[str, str] = Field(default_factory=dict)



class DefenseAction(str, Enum):
    """Supported Blue Team sanitization actions."""

    OPTICAL_BLUR = "optical_blur"
    LAMA_INPAINT = "lama_inpaint"
    SMART_CROP = "smart_crop"
    KEEP = "keep"


class QualityMetrics(BaseModel):
    """Image quality and structural preservation metrics."""

    ssim_full: float = Field(..., ge=-1.0, le=1.0)
    ssim_background: float = Field(..., ge=-1.0, le=1.0)
    psnr: float = Field(..., ge=0.0)
    area_retained_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    passed: bool
    fallback_applied: bool = False
    threshold_used: float = Field(..., ge=0.0, le=1.0)


class DefenseOperationResult(BaseModel):
    """Execution record for a single Blue Team operator invocation."""

    action: DefenseAction
    target_finding_ids: List[str] = Field(default_factory=list)
    backend: str
    params: Dict[str, Any] = Field(default_factory=dict)
    applied: bool
    message: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)


class BlueTeamReport(BaseModel):
    """Blue Team sanitization report for one adversarial round."""

    image_id: str
    round_index: int = Field(default=1, ge=1)
    operations: List[DefenseOperationResult] = Field(default_factory=list)
    quality: QualityMetrics
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    output_width: int = Field(..., gt=0)
    output_height: int = Field(..., gt=0)
    artifacts: Dict[str, str] = Field(default_factory=dict)


class PolicyPreset(BaseModel):
    """Compliance policy preset governing Red-Blue thresholds and defense mapping."""

    policy_id: str
    name: str
    description: str
    risk_threshold: float = Field(..., ge=0.0, le=1.0)
    geo_risk_threshold: float = Field(..., ge=0.0, le=1.0)
    min_ssim: float = Field(..., ge=0.0, le=1.0)
    min_background_ssim: float = Field(..., ge=0.0, le=1.0)
    max_rounds: int = Field(..., ge=1, le=20)
    blur_strength: float = Field(default=1.0, ge=0.1, le=5.0)
    dilation_px: int = Field(default=8, ge=0, le=64)
    min_crop_area_ratio: float = Field(default=0.6, ge=0.1, le=1.0)
    category_actions: Dict[str, DefenseAction] = Field(default_factory=dict)


class AdversarialRoundRecord(BaseModel):
    """Record of one Red -> Blue -> Retest adversarial round."""

    round_index: int = Field(..., ge=1)
    red_report: RedTeamReport
    blue_report: Optional[BlueTeamReport] = None
    retest_report: Optional[RedTeamReport] = None
    decision: str
    decision_reason: str = ""


class EditRecipeStep(BaseModel):
    """Single non-destructive, replayable Blue Team edit operation with round deltas."""

    round_index: int = Field(..., ge=1)
    step_index: int = Field(..., ge=1)
    action: str
    backend: str
    target_finding_ids: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)
    ssim_full: float = 1.0
    ssim_background: float = 1.0


class JudgeLayerTrace(BaseModel):
    """Hierarchical judge decision trace entry (L1 deterministic / L2 early-stop / L3 hetero VLM)."""

    round_index: int = Field(..., ge=1)
    layer: str
    decision: str
    reason: str = ""
    max_sharpness_retention: Optional[float] = None
    exposure_clip_delta: Optional[float] = None
    vlm_skipped: bool = False


class AdversarialResult(BaseModel):
    """Final output summary for a full Red-Blue adversarial session."""

    session_id: str
    image_id: str
    policy_id: str
    status: str
    total_rounds: int = Field(..., ge=1)
    initial_risk_score: float = Field(..., ge=0.0, le=1.0)
    final_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_reduction: float
    retest_passed: bool
    final_quality: Optional[QualityMetrics] = None
    rounds: List[AdversarialRoundRecord] = Field(default_factory=list)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    artifacts: Dict[str, str] = Field(default_factory=dict)
    # Hierarchical judge, rollback, non-destructive recipe & safety guard metadata
    edit_recipe: List[EditRecipeStep] = Field(default_factory=list)
    judge_trace: List[JudgeLayerTrace] = Field(default_factory=list)
    best_round_index: int = 1
    rolled_back_to_best: bool = False
    vlm_calls: int = 0
    injection_blocked: bool = False
    injection_reason: str = ""
