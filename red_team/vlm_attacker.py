"""Red Team VLM attacker implementations (OpenAI-compatible + offline Mock)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

from PIL import Image

from core.config import Settings, get_settings
from core.schemas import BoundingBox, PrivacyCategory, PrivacyFinding

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert Red Team visual privacy auditor. Identify all privacy-sensitive "
    "regions in the image (faces, license plates, house numbers, ID badges, distinctive "
    "landmarks/street signs that reveal geolocation, documents/text, screens, and reflections). "
    "Return ONLY valid JSON with the schema:\n"
    '{"findings": [{"category": "face|license_plate|house_number|badge_id|landmark|'
    'document_text|screen_info|reflection|other", "label": "short name", '
    '"confidence": 0.9, "risk_score": 0.85, "bbox_2d": [x1, y1, x2, y2], '
    '"reason": "why this leaks privacy"}]}\n'
    "Use normalized coordinates in [0.0, 1.0] (or [0, 1000])."
)

_RETEST_SYSTEM_PROMPT = (
    "You are a strict independent visual privacy retest auditor inspecting an ALREADY SANITIZED image. "
    "Report ONLY residual privacy targets that are STILL CLEARLY LEGIBLE or IDENTIFIABLE "
    "(e.g., readable license plate characters, readable house numbers/street signs, identifiable facial features, "
    "or readable document/screen text).\n"
    "STRICT RULES:\n"
    "1. Do NOT report blurred, erased, or inpainted regions where characters/faces can no longer be read.\n"
    "2. Do NOT report generic non-identifying background objects such as ordinary houses, residential areas, "
    "entire buildings, whole cars, roads, trees, or sky.\n"
    "3. Bounding boxes must tightly enclose the exact readable target, not round placeholder boxes.\n"
    '4. If all privacy targets are already safely obscured, return {"findings": []}.\n'
    "Return ONLY valid JSON:\n"
    '{"findings": [{"category": "face|license_plate|house_number|badge_id|landmark|'
    'document_text|screen_info|reflection|other", "label": "short name", '
    '"confidence": 0.8, "risk_score": 0.7, "bbox_2d": [x1, y1, x2, y2], '
    '"reason": "exact readable residual detail"}]}'
)

_PLACEHOLDER_KEYS = {
    "",
    "your_dashscope_api_key_here",
    "your_retest_api_key_here",
}


def _map_category(raw: str) -> PrivacyCategory:
    cleaned = str(raw or "other").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "plate": "license_plate",
        "car_plate": "license_plate",
        "license": "license_plate",
        "street_sign": "landmark",
        "sign": "landmark",
        "building": "landmark",
        "text": "document_text",
        "document": "document_text",
        "id_card": "badge_id",
        "badge": "badge_id",
        "screen": "screen_info",
        "mirror": "reflection",
    }
    cleaned = aliases.get(cleaned, cleaned)
    try:
        return PrivacyCategory(cleaned)
    except ValueError:
        return PrivacyCategory.OTHER


def _normalize_bbox(coords: Any) -> Optional[BoundingBox]:
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    try:
        vals = [float(v) for v in coords]
    except (TypeError, ValueError):
        return None

    if max(vals) > 1.0:
        vals = [v / 1000.0 for v in vals]

    x1 = max(0.0, min(1.0, vals[0]))
    y1 = max(0.0, min(1.0, vals[1]))
    x2 = max(0.0, min(1.0, vals[2]))
    y2 = max(0.0, min(1.0, vals[3]))
    if x1 >= x2 or y1 >= y2:
        return None
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def parse_vlm_findings(raw_text: str) -> List[PrivacyFinding]:
    """Parse VLM JSON response (with optional Markdown fences) into PrivacyFinding objects."""
    if not raw_text or not raw_text.strip():
        return []

    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if obj_match:
            try:
                parsed = json.loads(obj_match.group(1))
            except json.JSONDecodeError:
                return []
        else:
            return []

    if isinstance(parsed, dict):
        items = parsed.get("findings", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    if not isinstance(items, list):
        return []

    findings: List[PrivacyFinding] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        bbox = _normalize_bbox(item.get("bbox_2d") or item.get("bbox"))
        if bbox is None:
            continue
        conf = max(0.0, min(1.0, float(item.get("confidence", 0.7))))
        risk = max(0.0, min(1.0, float(item.get("risk_score", conf))))
        category = _map_category(item.get("category", "other"))
        label = str(item.get("label") or category.value).strip()[:64]
        reason = str(item.get("reason") or "").strip()[:300]
        findings.append(
            PrivacyFinding(
                finding_id=f"f_{idx + 1}",
                category=category,
                label=label,
                confidence=conf,
                risk_score=risk,
                bbox=bbox,
                reason=reason,
            )
        )
    return findings


def _encode_image_base64(image: Image.Image, max_side: int = 1280) -> str:
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class BaseVLMAttacker(ABC):
    """Abstract base class for Red Team and Retest VLM attackers."""

    model_name: str

    @abstractmethod
    def analyze(self, image: Image.Image) -> Tuple[List[PrivacyFinding], str]:
        """Inspect an image and return detected findings plus raw response text."""


class OpenAICompatibleVLMAttacker(BaseVLMAttacker):
    """VLM attacker using any OpenAI-compatible multimodal Chat Completions endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout: float = 60.0,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
    ) -> None:
        from openai import OpenAI

        self.model_name = model_name
        self._system_prompt = system_prompt or _SYSTEM_PROMPT
        self._user_prompt = user_prompt or "Detect all privacy risks in this image and output JSON only."
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def analyze(self, image: Image.Image) -> Tuple[List[PrivacyFinding], str]:
        b64_img = _encode_image_base64(image)
        resp = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.1,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self._user_prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                },
            ],
        )
        raw_text = resp.choices[0].message.content or ""
        return parse_vlm_findings(raw_text), raw_text


class MockVLMAttacker(BaseVLMAttacker):
    """Deterministic offline VLM attacker for unit tests and API-key-free prototyping."""

    def __init__(self, model_name: str = "mock-vlm-attacker-v1") -> None:
        self.model_name = model_name

    def analyze(self, image: Image.Image) -> Tuple[List[PrivacyFinding], str]:
        w, h = image.size
        # Deterministic region selection based on aspect ratio and image dimensions
        seed_shift = ((w + h) % 5) * 0.015
        findings = [
            PrivacyFinding(
                finding_id="f_1",
                category=PrivacyCategory.LICENSE_PLATE,
                label="mock_plate_or_sign",
                confidence=0.91,
                risk_score=0.86,
                bbox=BoundingBox(
                    x1=round(0.32 + seed_shift, 4),
                    y1=0.62,
                    x2=round(0.62 + seed_shift, 4),
                    y2=0.78,
                ),
                reason="Mock detection simulating plate/sign text exposure.",
            ),
            PrivacyFinding(
                finding_id="f_2",
                category=PrivacyCategory.LANDMARK,
                label="mock_landmark_facade",
                confidence=0.82,
                risk_score=0.74,
                bbox=BoundingBox(
                    x1=0.12,
                    y1=0.14,
                    x2=round(0.42 - seed_shift, 4),
                    y2=0.45,
                ),
                reason="Mock detection simulating distinctive building/street landmark.",
            ),
        ]
        raw_json = json.dumps(
            {"findings": [f.model_dump(mode="json") for f in findings]},
            ensure_ascii=False,
        )
        return findings, raw_json


def create_vlm_attacker(
    settings: Optional[Settings] = None,
    role: str = "red",
    force_mock: bool = False,
) -> BaseVLMAttacker:
    """Instantiate an OpenAI-compatible VLM attacker or fall back to MockVLMAttacker."""
    cfg = settings or get_settings()
    if role == "retest":
        base_url = cfg.retest_vlm_base_url
        api_key = cfg.retest_vlm_api_key.strip()
        model_name = cfg.retest_vlm_model
    else:
        base_url = cfg.red_vlm_base_url
        api_key = cfg.red_vlm_api_key.strip()
        model_name = cfg.red_vlm_model

    if force_mock or cfg.vlm_use_mock or api_key in _PLACEHOLDER_KEYS:
        logger.info("Using MockVLMAttacker for role='%s'", role)
        return MockVLMAttacker(model_name=f"mock-{model_name}")

    if role == "retest":
        return OpenAICompatibleVLMAttacker(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            system_prompt=_RETEST_SYSTEM_PROMPT,
            user_prompt=(
                "Audit this sanitized image strictly. List ONLY still-readable text/plates/numbers "
                "or still-identifiable faces. Return {\"findings\": []} if none remain."
            ),
        )
    return OpenAICompatibleVLMAttacker(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
    )
