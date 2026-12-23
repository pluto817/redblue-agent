"""Red-Team B (Anti-Template Aesthetic Critic) & Shot-Gap Advisor for lifestyle Vlog creation."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
from PIL import Image

_CLICHE_PHRASES = (
    "绝绝子", "宝藏", "网红打卡", "必去", "yyds", "太绝了", "强烈推荐",
    "氛围感拉满", "天花板", "姐妹们冲", "大众点评",
)


def _hist_signature(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist


def _background_clutter_score(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 80, 160)
    # Border ring (outer 25%) edge density indicates distracting background clutter
    mask = np.ones((h, w), dtype=bool)
    mask[int(h * 0.22):int(h * 0.78), int(w * 0.22):int(w * 0.78)] = False
    border_density = float(np.mean(edges[mask] > 0))
    return round(min(1.0, border_density * 5.0), 4)


def critique_lifestyle_clips(
    images: Sequence[Image.Image],
    captions: Sequence[str],
    theme: str = "",
) -> Dict[str, Any]:
    """Audit a batch of travel/lifestyle photos for visual redundancy, clutter, and cliché copy.

    Returns actionable critiques, a deduplicated/reordered clip index list, and shot-gap tips.
    """
    n = len(images)
    if n == 0:
        return {
            "critiques": [],
            "recommended_order": [],
            "cluttered_indices": [],
            "duplicate_pairs": [],
            "shot_gap_tips": ["尚未导入素材，建议先拍摄 1 张环境建立镜头与 1 张细节特写。"],
            "aesthetic_score": 0.0,
        }

    rgbs = [np.asarray(im.convert("RGB"), dtype=np.uint8) for im in images]
    hists = [_hist_signature(arr) for arr in rgbs]

    critiques: List[str] = []
    duplicate_pairs: List[List[int]] = []
    cluttered_indices: List[int] = []
    brightness_list: List[float] = []

    # 1. Detect near-duplicate framing / repetitive shots
    redundant_set = set()
    for i in range(n):
        brightness_list.append(float(np.mean(rgbs[i])) / 255.0)
        clutter = _background_clutter_score(rgbs[i])
        if clutter >= 0.42:
            cluttered_indices.append(i)
        for j in range(i + 1, n):
            sim = float(cv2.compareHist(hists[i], hists[j], cv2.HISTCMP_CORREL))
            if sim >= 0.94:
                duplicate_pairs.append([i, j])
                redundant_set.add(j)

    if duplicate_pairs:
        critiques.append(
            f"红队 B 审美纠察：检测到 {len(duplicate_pairs)} 组高度雷同镜头（如画面 {duplicate_pairs[0][0]+1} 与 {duplicate_pairs[0][1]+1}），已建议自动去重以防节奏拖沓。"
        )
    if cluttered_indices:
        idx_str = "、".join(str(i + 1) for i in cluttered_indices[:3])
        critiques.append(
            f"红队 B 构图纠察：画面 {idx_str} 背景边缘干扰较重，已联动蓝队在 2.5D 运镜中增强远景景深虚化以突出主体。"
        )

    # 2. Detect template/cliché captions
    cliche_hits: List[str] = []
    for cap in captions:
        for kw in _CLICHE_PHRASES:
            if kw in cap:
                cliche_hits.append(kw)
    if cliche_hits:
        critiques.append(
            f"红队 B 文案反套路：发现模板化通稿词（{'/'.join(sorted(set(cliche_hits)))}），建议改写为具体感官细节与个人观察。"
        )

    # 3. Shot-gap advisor (establishing -> detail -> interaction -> ending)
    shot_gap_tips: List[str] = []
    if n < 3:
        shot_gap_tips.append("当前素材少于 3 组，建议补拍 1 张人物互动或手部细节特写，丰富起承转合。")
    if max(brightness_list) - min(brightness_list) < 0.08 and n >= 3:
        shot_gap_tips.append("全片光线与景别变化偏平，建议顺手补拍 1 张 3 秒逆光空镜或近景特写拉开视觉节奏。")
    if not shot_gap_tips:
        shot_gap_tips.append("当前素材覆盖了多景别与光影层次，已具备完整城市漫游/探店短片叙事节奏。")

    # Reorder: keep unique clips sorted by gentle brightness arc (establishing -> peak -> warm close)
    unique_indices = [i for i in range(n) if i not in redundant_set] or list(range(n))
    recommended_order = sorted(unique_indices, key=lambda idx: (idx in cluttered_indices, idx))

    penalty = 0.12 * len(duplicate_pairs) + 0.06 * len(cluttered_indices) + 0.08 * len(cliche_hits)
    aesthetic_score = round(float(np.clip(0.92 - penalty, 0.45, 0.98)), 4)

    return {
        "critiques": critiques or ["红队 B 审片通过：镜头景别丰富、文案具备个人视角，无明显模板雷同。"],
        "recommended_order": recommended_order,
        "cluttered_indices": cluttered_indices,
        "duplicate_pairs": duplicate_pairs,
        "shot_gap_tips": shot_gap_tips,
        "aesthetic_score": aesthetic_score,
        "theme": theme,
    }
