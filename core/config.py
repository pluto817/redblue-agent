"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global settings for the visual privacy red-blue adversarial system."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary Red Team VLM (DashScope OpenAI-compatible by default)
    red_vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    red_vlm_api_key: str = ""
    red_vlm_model: str = "qwen2.5-vl-72b-instruct"

    # Heterogeneous Retest VLM
    retest_vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    retest_vlm_api_key: str = ""
    retest_vlm_model: str = "qwen-vl-max"

    # Offline / Mock switch
    vlm_use_mock: bool = False

    # Local model cache and 8 GB VRAM scheduling
    model_cache_dir: Path = Field(default=Path("models_cache"))
    vram_budget_gb: float = Field(default=5.5, ge=0.5, le=24.0)
    device: str = "cuda"
    sam_model_name: str = "mobile_sam.pt"

    def resolve_device(self) -> str:
        """Return 'cuda' only when configured and CUDA is actually available."""
        if self.device.lower().startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                return "cpu"
        return "cpu"

    def ensure_cache_dir(self) -> Path:
        """Create and return the resolved model cache directory with isolated HF/YOLO paths."""
        resolved = self.model_cache_dir.resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        hf_home = resolved / "hf_home"
        hf_home.mkdir(parents=True, exist_ok=True)
        yolo_cfg = resolved / "ultralytics_cfg"
        yolo_cfg.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))
        return resolved


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached settings (useful in unit tests)."""
    get_settings.cache_clear()
