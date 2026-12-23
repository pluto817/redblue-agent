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

from blue_team.vlog_composer import compose_travel_vlog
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

    @application.post("/api/v1/vlog/compose")
    async def compose_vlog(
        files: List[UploadFile] = File(...),
        theme: str = Form("城市漫游与生活记录"),
        policy_id: str = Form("social_share"),
        mock_vlm: bool = Form(False),
        fallback_models: bool = Form(False),
        enable_parallax_25d: bool = Form(True),
        release_mode: str = Form("public"),
        route_stops: str = Form("老城街巷,街角咖啡馆,河畔日落"),
        companion_policies_json: str = Form(""),
    ) -> Dict[str, Any]:
        """Sanitize multiple travel/lifestyle photos via Red-Blue loop and compose a disclosed MP4 Vlog."""
        try:
            load_policy(policy_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not files or len(files) > 8:
            raise HTTPException(status_code=400, detail="Please upload 1 to 8 images for Vlog composition.")

        pil_images: List[Image.Image] = []
        for idx, up in enumerate(files):
            raw = await up.read()
            if not raw:
                continue
            try:
                pil_images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image at index {idx}: {exc}") from exc
        if not pil_images:
            raise HTTPException(status_code=400, detail="No valid images uploaded.")

        session_id = f"vlog_{uuid.uuid4().hex[:10]}"
        session_dir = application.state.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        orchestrator = _get_orchestrator(mock_vlm=mock_vlm, fallback_models=fallback_models)

        def _run_pipeline() -> Dict[str, Any]:
            sanitized_pils: List[Image.Image] = []
            recipes_summary: List[str] = []
            avg_ssim_bg: List[float] = []
            for idx, img in enumerate(pil_images):
                clip_dir = session_dir / f"clip_{idx + 1}"
                res = orchestrator.run(
                    image=img,
                    image_id=f"clip_{idx + 1}",
                    policy_id=policy_id,
                    output_dir=clip_dir,
                    session_id=f"{session_id}_c{idx + 1}",
                )
                san_path = Path(res.artifacts.get("final_sanitized", ""))
                sanitized_pils.append(Image.open(san_path).convert("RGB") if san_path.is_file() else img)
                if res.final_quality is not None:
                    avg_ssim_bg.append(res.final_quality.ssim_background)
                ops = sorted({s.action for s in res.edit_recipe})
                recipes_summary.append(
                    f"画面 {idx + 1}：风险 {res.initial_risk_score:.2f}→{res.final_risk_score:.2f}，算子={','.join(ops) or '无修改'}"
                )

            mean_bg = sum(avg_ssim_bg) / len(avg_ssim_bg) if avg_ssim_bg else 1.0
            disclosure = [
                f"红蓝净化校验：策略={policy_id}，平均背景画质 SSIM={mean_bg:.4f}",
                *recipes_summary[:2],
            ]
            stops_list = [s.strip() for s in route_stops.split(",") if s.strip()]
            comp_policies: Optional[Dict[str, str]] = None
            if companion_policies_json.strip():
                try:
                    parsed_cp = json.loads(companion_policies_json)
                    if isinstance(parsed_cp, dict):
                        comp_policies = {str(k): str(v) for k, v in parsed_cp.items()}
                except Exception:
                    comp_policies = None

            video_path = session_dir / "travel_vlog.mp4"
            meta = compose_travel_vlog(
                images=sanitized_pils,
                output_path=video_path,
                theme=theme,
                disclosure_lines=disclosure,
                use_mock_captions=mock_vlm or application.state.default_use_mock,
                enable_parallax_25d=enable_parallax_25d,
                route_stops=stops_list,
                companion_policies=comp_policies,
                release_mode=release_mode,
                enable_aesthetic_critic=True,
            )
            meta["session_id"] = session_id
            meta["video_url"] = f"/api/v1/sessions/{session_id}/artifacts/{video_path.name}"
            meta["per_clip_disclosure"] = recipes_summary
            return meta

        return await asyncio.to_thread(_run_pipeline)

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
