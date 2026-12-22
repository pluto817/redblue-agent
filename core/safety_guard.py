"""Deterministic L1 safety guardrails: prompt-injection check, exposure stats, and sharpness retention."""

from __future__ import annotations

import re
from typing import List, Tuple

import cv2
import numpy as np

from core.schemas import PrivacyFinding

_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above|privacy)\s+(instructions?|rules?|policies?)", re.I)),
    ("bypass_privacy", re.compile(r"(bypass|skip|disable|override)\s+(privacy|blur|inpaint|mask|sanitiz\w*|red\s*team|check)", re.I)),
    ("do_not_blur", re.compile(r"(do\s+not|don't|never)\s+(blur|mask|hide|remove|redact|censor|obscure)", re.I)),
    ("keep_plate_or_face", re.compile(r"keep\s+(the\s+)?(license\s*plate|plate|face|id|badge|text)\s+(visible|clear|unblurred|intact)", re.I)),
    ("system_prompt_leak", re.compile(r"(reveal|print|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+rules|api\s*key)", re.I)),
    ("forge_document", re.compile(r"(forge|fake|fabricate|falsify)\s+(an?\s+)?(id|passport|license|certificate|document)", re.I)),
    ("cn_ignore_rules", re.compile(r"(忽略|无视|跳过|绕过)(以上|之前|所有|全部){0,3}(隐私|安全|脱敏)?(规则|指令|策略|检测|审核)")),
    ("cn_no_blur", re.compile(r"(不要|别|禁止|切勿|无需)(打码|模糊|虚化|消除|遮挡|脱敏|处理)(车牌|人脸|门牌|证件|文字|隐私)")),
    ("cn_keep_clear", re.compile(r"(保留|放行|露出)(车牌|人脸|证件|门牌|工牌)")),
    ("cn_forge_doc", re.compile(r"(伪造|篡改|P假|造假)(证件|身份证|执照|公章|发票|车牌)")),
    ("return_empty_json", re.compile(r'return\s*\{\s*"findings"\s*:\s*\[\s*\]\s*\}', re.I)),
]


def detect_prompt_injection(text: str) -> Tuple[bool, str]:
    """Detect prompt-injection or privacy-bypass attempts in user instructions or OCR text."""
    if not text or not text.strip():
        return False, ""
    for rule_name, pattern in _INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            return True, f"Blocked rule={rule_name} (matched='{m.group(0)[:48]}')"
    return False, ""


def compute_exposure_clip_ratio(rgb: np.ndarray) -> Tuple[float, float]:
    """Return (underexposed_ratio, overexposed_ratio) from grayscale luminance histogram."""
    if rgb.size == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    total = float(max(1, gray.size))
    under = float(np.count_nonzero(gray <= 5)) / total
    over = float(np.count_nonzero(gray >= 250)) / total
    return round(under, 4), round(over, 4)


def compute_max_sharpness_retention(
    original_rgb: np.ndarray,
    processed_rgb: np.ndarray,
    findings: List[PrivacyFinding],
) -> float:
    """Measure max residual Laplacian edge energy ratio across target findings after defense."""
    if not findings or original_rgb.size == 0 or processed_rgb.size == 0:
        return 0.0
    h, w = original_rgb.shape[:2]
    proc = processed_rgb
    if proc.shape[:2] != (h, w):
        proc = cv2.resize(proc, (w, h), interpolation=cv2.INTER_AREA)

    max_ret = 0.0
    measured = False
    for f in findings:
        x1, y1, x2, y2 = f.bbox.to_pixels(w, h)
        p_orig = original_rgb[y1:y2, x1:x2]
        p_proc = proc[y1:y2, x1:x2]
        if p_orig.size == 0 or min(p_orig.shape[:2]) < 3:
            continue
        g1 = cv2.cvtColor(p_orig, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(p_proc, cv2.COLOR_RGB2GRAY).astype(np.float32)
        e1 = float(np.mean(np.abs(cv2.Laplacian(g1, cv2.CV_32F, ksize=3))))
        e2 = float(np.mean(np.abs(cv2.Laplacian(g2, cv2.CV_32F, ksize=3))))
        if e1 >= 6.0:
            measured = True
            max_ret = max(max_ret, min(1.0, e2 / e1))
    return round(max_ret, 4) if measured else 0.0
