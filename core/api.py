"""FastAPI service exposing Red-Blue adversarial run, SSE streaming, policies, and artifacts."""

from __future__ import annotations

import asyncio
import io
import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from core.adversarial_graph import AdversarialOrchestrator
from core.config import get_settings
from core.policy_loader import list_policies, load_policy
from core.schemas import AdversarialResult, PolicyPreset
from core.vram_manager import get_vram_manager

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _rewrite_artifact_urls(result: AdversarialResult, session_dir: Path) -> AdversarialResult:
    """Convert local artifact file paths into downloadable API URLs."""
    mapped: Dict[str, str] = {}
    for key, raw_path in result.artifacts.items():
        p = Path(raw_path)
        if p.exists():
            mapped[key] = f"/api/v1/sessions/{result.session_id}/artifacts/{p.name}"
        else:
            mapped[key] = raw_path
    result.artifacts = mapped
    return result


def _format_sse(event_type: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {payload}\n\n"


def create_app(
    sessions_dir: Optional[Path] = None,
    default_use_mock: bool = False,
    default_fallback_models: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Visual Privacy Red-Blue Adversarial System",
        version="0.1.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    base_sessions_dir = sessions_dir or Path("evals/outputs/api_sessions")
    base_sessions_dir.mkdir(parents=True, exist_ok=True)

    application.state.sessions_dir = base_sessions_dir
    application.state.default_use_mock = default_use_mock
    application.state.default_fallback_models = default_fallback_models
    application.state.orchestrators = {}

    def _get_orchestrator(mock_vlm: bool, fallback_models: bool) -> AdversarialOrchestrator:
        eff_mock = mock_vlm or application.state.default_use_mock
        eff_fallback = fallback_models or application.state.default_fallback_models
        key = (eff_mock, eff_fallback)
        cached = application.state.orchestrators.get(key)
        if cached is None:
            cached = AdversarialOrchestrator(
                vram_manager=get_vram_manager(),
                use_mock=eff_mock,
                use_fallback_models=eff_fallback,
            )
            application.state.orchestrators[key] = cached
        return cached

    @application.get("/health")
    def health() -> Dict[str, Any]:
        cfg = get_settings()
        vram = get_vram_manager().get_vram_stats()
        policies = list_policies()
        return {
            "status": "ok",
            "device": cfg.resolve_device(),
            "vram": vram,
            "policies_count": len(policies),
        }

    @application.get("/api/v1/policies", response_model=List[PolicyPreset])
    def get_policies() -> List[PolicyPreset]:
        return list_policies()

    @application.get("/api/v1/policies/{policy_id}", response_model=PolicyPreset)
    def get_policy(policy_id: str) -> PolicyPreset:
        try:
            return load_policy(policy_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/v1/adversarial/run", response_model=AdversarialResult)
    async def run_adversarial(
        file: UploadFile = File(...),
        policy_id: str = Form("social_share"),
        max_rounds: Optional[int] = Form(None),
        mock_vlm: bool = Form(False),
        fallback_models: bool = Form(False),
        user_instruction: str = Form(""),
    ) -> AdversarialResult:
        try:
            load_policy(policy_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        try:
            pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

        session_id = uuid.uuid4().hex[:12]
        session_dir = application.state.sessions_dir / session_id
        image_id = Path(file.filename or "upload.png").stem or "upload"
        orchestrator = _get_orchestrator(mock_vlm=mock_vlm, fallback_models=fallback_models)

        result = await asyncio.to_thread(
            orchestrator.run,
            image=pil_image,
            image_id=image_id,
            policy_id=policy_id,
            max_rounds=max_rounds,
            output_dir=session_dir,
            session_id=session_id,
            user_instruction=user_instruction,
        )
        return _rewrite_artifact_urls(result, session_dir)

    @application.post("/api/v1/adversarial/stream")
    async def stream_adversarial(
        file: UploadFile = File(...),
        policy_id: str = Form("social_share"),
        max_rounds: Optional[int] = Form(None),
        mock_vlm: bool = Form(False),
        fallback_models: bool = Form(False),
        user_instruction: str = Form(""),
    ) -> StreamingResponse:
        try:
            load_policy(policy_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        try:
            pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

        session_id = uuid.uuid4().hex[:12]
        session_dir = application.state.sessions_dir / session_id
        image_id = Path(file.filename or "upload.png").stem or "upload"
        orchestrator = _get_orchestrator(mock_vlm=mock_vlm, fallback_models=fallback_models)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()

        def sink(event_type: str, payload: Dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))

        def worker() -> None:
            try:
                result = orchestrator.run(
                    image=pil_image,
                    image_id=image_id,
                    policy_id=policy_id,
                    max_rounds=max_rounds,
                    output_dir=session_dir,
                    session_id=session_id,
                    event_sink=sink,
                    user_instruction=user_instruction,
                )
                result = _rewrite_artifact_urls(result, session_dir)
                sink("result", result.model_dump(mode="json"))
            except Exception as exc:
                sink("error", {"session_id": session_id, "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def event_generator():
            # Initial SSE comment forces immediate HTTP chunked flush on mobile clients
            yield ": connected\n\n"
            await asyncio.sleep(0)
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_type, payload = item
                yield _format_sse(ev_type, payload)
                await asyncio.sleep(0)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/v1/sessions/{session_id}/artifacts/{filename}")
    def get_artifact(session_id: str, filename: str) -> FileResponse:
        if not _SAFE_NAME_RE.match(session_id) or not _SAFE_NAME_RE.match(filename):
            raise HTTPException(status_code=400, detail="Invalid session_id or filename.")
        target = (application.state.sessions_dir / session_id / filename).resolve()
        base_resolved = application.state.sessions_dir.resolve()
        if not str(target).startswith(str(base_resolved)) or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found.")
        return FileResponse(path=str(target))

    return application


app = create_app()
