"""Unit tests for Phase 1.0 core configuration, schemas, and VRAMManager."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config import Settings, clear_settings_cache, get_settings
from core.schemas import BoundingBox, GeoAttribution, PrivacyCategory, PrivacyFinding, RedTeamReport, RiskLevel
from core.vram_manager import VRAMManager


class _FakeTensorModel:
    """Minimal mock model tracking `.to(device)` calls and optional OOM simulation."""

    def __init__(self, fail_cuda: bool = False) -> None:
        self.device = "cpu"
        self.fail_cuda = fail_cuda
        self.moves: list[str] = []

    def to(self, device: str) -> "_FakeTensorModel":
        if self.fail_cuda and device.startswith("cuda"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.device = device
        self.moves.append(device)
        return self


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_cache()
    monkeypatch.setenv("VRAM_BUDGET_GB", "5.5")
    monkeypatch.setenv("VLM_USE_MOCK", "true")
    monkeypatch.delenv("RED_VLM_BASE_URL", raising=False)
    cfg = Settings(_env_file=None)
    assert isinstance(cfg, Settings)
    assert cfg.vram_budget_gb == 5.5
    assert cfg.vlm_use_mock is True
    assert "dashscope.aliyuncs.com" in cfg.red_vlm_base_url
    clear_settings_cache()


def test_bounding_box_validation_and_pixels() -> None:
    box = BoundingBox(x1=0.1, y1=0.2, x2=0.5, y2=0.8)
    px1, py1, px2, py2 = box.to_pixels(1000, 500)
    assert (px1, py1, px2, py2) == (100, 100, 500, 400)

    with pytest.raises(ValidationError):
        BoundingBox(x1=0.6, y1=0.2, x2=0.4, y2=0.8)


def test_red_team_report_schema() -> None:
    finding = PrivacyFinding(
        finding_id="f_1",
        category=PrivacyCategory.LICENSE_PLATE,
        label="plate",
        confidence=0.95,
        risk_score=0.9,
        bbox=BoundingBox(x1=0.2, y1=0.5, x2=0.4, y2=0.6),
    )
    report = RedTeamReport(
        image_id="img_01",
        image_width=800,
        image_height=600,
        findings=[finding],
        geo_attribution=GeoAttribution(geo_risk_score=0.4, entropy=1.1),
        overall_risk_score=0.75,
        risk_level=RiskLevel.HIGH,
        vlm_model="mock-vlm",
    )
    assert report.risk_level == RiskLevel.HIGH
    assert len(report.findings) == 1


def test_vram_manager_stage_eviction_and_oom_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force target_device="cuda" regardless of CI environment inside this unit test
    monkeypatch.setattr(VRAMManager, "_normalize_target_device", staticmethod(lambda d: d))
    mgr = VRAMManager(budget_gb=2.5, target_device="cuda")

    sam_model = _FakeTensorModel()
    geo_model = _FakeTensorModel()
    lama_model = _FakeTensorModel()
    oom_model = _FakeTensorModel(fail_cuda=True)

    mgr.register("sam", stage="red_team", estimated_gb=0.6, loader=lambda: sam_model)
    mgr.register("geo", stage="red_team", estimated_gb=1.4, loader=lambda: geo_model)
    mgr.register("lama", stage="blue_team", estimated_gb=2.0, loader=lambda: lama_model)
    mgr.register("oom_net", stage="blue_team", estimated_gb=2.0, loader=lambda: oom_model)

    _, dev1 = mgr.acquire("sam")
    _, dev2 = mgr.acquire("geo")
    assert dev1 == "cuda" and dev2 == "cuda"
    assert mgr.get_vram_stats()["estimated_gpu_gb"] == 2.0

    # Switching to blue_team must offload red_team models back to CPU
    _, dev3 = mgr.acquire("lama")
    assert dev3 == "cuda"
    assert sam_model.device == "cpu"
    assert geo_model.device == "cpu"
    assert mgr.get_vram_stats()["estimated_gpu_gb"] == 2.0

    # Simulated OOM falls back to CPU cleanly
    _, dev4 = mgr.acquire("oom_net")
    assert dev4 == "cpu"
    assert oom_model.device == "cpu"

    mgr.offload_all()
    assert mgr.get_vram_stats()["estimated_gpu_gb"] == 0.0
