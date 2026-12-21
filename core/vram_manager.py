"""Stage-aware VRAM manager tailored for 8 GB GPU laptops."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ManagedModelEntry:
    """Registry entry for a lazily loaded local model."""

    name: str
    stage: str
    estimated_gb: float
    loader: Callable[[], Any]
    model: Optional[Any] = None
    device: str = "unloaded"


def _is_oom_error(exc: BaseException) -> bool:
    """Detect PyTorch CUDA out-of-memory exceptions reliably."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


def _move_to_device(model: Any, device: str) -> Any:
    """Move a torch module or wrapper with `.to()` to the requested device."""
    if model is None:
        return None
    if hasattr(model, "to"):
        try:
            moved = model.to(device)
            return moved if moved is not None else model
        except TypeError:
            # Some wrappers return None or manage inner `.model`
            return model
    if hasattr(model, "model") and hasattr(model.model, "to"):
        model.model.to(device)
    return model


def _empty_cuda_cache() -> None:
    """Release cached CUDA memory without failing when CUDA is unavailable."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class VRAMManager:
    """Deterministic stage-aware model lifecycle and VRAM budget scheduler."""

    def __init__(self, budget_gb: float = 5.5, target_device: str = "cuda") -> None:
        self.budget_gb = budget_gb
        self.target_device = self._normalize_target_device(target_device)
        self._entries: Dict[str, ManagedModelEntry] = {}

    @staticmethod
    def _normalize_target_device(device: str) -> str:
        if device.lower().startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                return "cpu"
            return "cpu"
        return "cpu"

    def register(
        self,
        name: str,
        stage: str,
        estimated_gb: float,
        loader: Callable[[], Any],
        overwrite: bool = True,
    ) -> None:
        """Register a local model loader under a specific adversarial stage."""
        if name in self._entries and not overwrite:
            return
        self._entries[name] = ManagedModelEntry(
            name=name,
            stage=stage,
            estimated_gb=max(0.0, float(estimated_gb)),
            loader=loader,
        )

    def _current_gpu_estimated_gb(self) -> float:
        return sum(
            entry.estimated_gb
            for entry in self._entries.values()
            if entry.model is not None and entry.device.startswith("cuda")
        )

    def _evict_for_budget(self, incoming: ManagedModelEntry) -> None:
        """Offload conflicting-stage models first, then other GPU models if over budget."""
        freed_any = False
        for entry in self._entries.values():
            if entry.name == incoming.name or entry.model is None:
                continue
            if entry.device.startswith("cuda") and entry.stage != incoming.stage:
                logger.info("Offloading model '%s' (stage=%s) to CPU", entry.name, entry.stage)
                entry.model = _move_to_device(entry.model, "cpu")
                entry.device = "cpu"
                freed_any = True

        if self._current_gpu_estimated_gb() + incoming.estimated_gb > self.budget_gb:
            for entry in self._entries.values():
                if entry.name == incoming.name or entry.model is None:
                    continue
                if entry.device.startswith("cuda"):
                    logger.info("Evicting model '%s' to CPU to respect VRAM budget", entry.name)
                    entry.model = _move_to_device(entry.model, "cpu")
                    entry.device = "cpu"
                    freed_any = True
                    if self._current_gpu_estimated_gb() + incoming.estimated_gb <= self.budget_gb:
                        break

        if freed_any:
            _empty_cuda_cache()

    def acquire(self, name: str, device: Optional[str] = None) -> tuple[Any, str]:
        """Ensure a registered model is loaded and placed on the target device."""
        if name not in self._entries:
            raise KeyError(f"Model '{name}' is not registered in VRAMManager")

        entry = self._entries[name]
        desired = self._normalize_target_device(device or self.target_device)

        if entry.model is None:
            if desired.startswith("cuda"):
                self._evict_for_budget(entry)
            entry.model = entry.loader()
            entry.device = "cpu"

        if desired.startswith("cuda"):
            if not entry.device.startswith("cuda"):
                self._evict_for_budget(entry)
            try:
                entry.model = _move_to_device(entry.model, desired)
                entry.device = desired
                return entry.model, entry.device
            except Exception as exc:
                if _is_oom_error(exc):
                    logger.warning(
                        "CUDA OOM while loading '%s'; clearing cache and falling back to CPU",
                        name,
                    )
                    self.offload_all()
                    entry.model = _move_to_device(entry.model, "cpu")
                    entry.device = "cpu"
                    return entry.model, "cpu"
                raise

        if entry.device != "cpu":
            entry.model = _move_to_device(entry.model, "cpu")
            entry.device = "cpu"
            _empty_cuda_cache()
        return entry.model, "cpu"

    def offload_stage(self, stage: str) -> List[str]:
        """Move all GPU-resident models in the given stage back to CPU."""
        offloaded: List[str] = []
        for entry in self._entries.values():
            if entry.stage == stage and entry.model is not None and entry.device.startswith("cuda"):
                entry.model = _move_to_device(entry.model, "cpu")
                entry.device = "cpu"
                offloaded.append(entry.name)
        if offloaded:
            _empty_cuda_cache()
        return offloaded

    def offload_all(self) -> List[str]:
        """Move all GPU-resident models back to CPU and clear CUDA cache."""
        offloaded: List[str] = []
        for entry in self._entries.values():
            if entry.model is not None and entry.device.startswith("cuda"):
                entry.model = _move_to_device(entry.model, "cpu")
                entry.device = "cpu"
                offloaded.append(entry.name)
        _empty_cuda_cache()
        return offloaded

    def get_vram_stats(self) -> Dict[str, Any]:
        """Return current estimated budget usage and live PyTorch CUDA memory metrics."""
        stats: Dict[str, Any] = {
            "budget_gb": self.budget_gb,
            "target_device": self.target_device,
            "estimated_gpu_gb": round(self._current_gpu_estimated_gb(), 3),
            "models": {
                name: {
                    "stage": entry.stage,
                    "estimated_gb": entry.estimated_gb,
                    "device": entry.device,
                    "loaded": entry.model is not None,
                }
                for name, entry in self._entries.items()
            },
            "cuda_available": False,
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "max_allocated_gb": 0.0,
        }
        try:
            import torch

            if torch.cuda.is_available():
                gib = 1024**3
                stats["cuda_available"] = True
                stats["allocated_gb"] = round(torch.cuda.memory_allocated() / gib, 4)
                stats["reserved_gb"] = round(torch.cuda.memory_reserved() / gib, 4)
                stats["max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / gib, 4)
        except Exception:
            pass
        return stats


_GLOBAL_VRAM_MANAGER: Optional[VRAMManager] = None


def get_vram_manager(budget_gb: Optional[float] = None, target_device: Optional[str] = None) -> VRAMManager:
    """Return process-wide VRAMManager singleton."""
    global _GLOBAL_VRAM_MANAGER
    if _GLOBAL_VRAM_MANAGER is None:
        from core.config import get_settings

        settings = get_settings()
        _GLOBAL_VRAM_MANAGER = VRAMManager(
            budget_gb=budget_gb if budget_gb is not None else settings.vram_budget_gb,
            target_device=target_device or settings.resolve_device(),
        )
    return _GLOBAL_VRAM_MANAGER


def reset_vram_manager() -> None:
    """Reset the singleton (primarily for isolated unit tests)."""
    global _GLOBAL_VRAM_MANAGER
    if _GLOBAL_VRAM_MANAGER is not None:
        _GLOBAL_VRAM_MANAGER.offload_all()
    _GLOBAL_VRAM_MANAGER = None
