"""Smart edge-privacy cropping operator with subject-saliency protection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.schemas import PrivacyFinding


class SmartCropOperator:
    """Evaluates directional crops to remove edge privacy cues without harming the subject."""

    def __init__(self, margin_px: int = 8) -> None:
        self.margin_px = max(0, int(margin_px))

    @staticmethod
    def _subject_centroid(
        image_rgb: np.ndarray,
        forbidden_boxes: List[Tuple[int, int, int, int]],
    ) -> Tuple[float, float]:
        """Estimate the visual center of mass of non-sensitive foreground structures."""
        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        energy = np.sqrt(gx * gx + gy * gy) + 1e-3

        for x1, y1, x2, y2 in forbidden_boxes:
            energy[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0.0

        # Bias lightly toward center so flat backgrounds still protect center composition
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        center_prior = np.exp(-(((xx - w / 2.0) / (w * 0.45)) ** 2 + ((yy - h / 2.0) / (h * 0.45)) ** 2))
        weights = energy * (0.35 + 0.65 * center_prior)
        total = float(weights.sum())
        if total <= 1e-6:
            return w / 2.0, h / 2.0
        cx = float((weights * xx).sum() / total)
        cy = float((weights * yy).sum() / total)
        return cx, cy

    def apply(
        self,
        image_rgb: np.ndarray,
        target_findings: List[PrivacyFinding],
        min_area_ratio: float = 0.60,
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], bool, Dict[str, Any]]:
        """Try to crop out edge `target_findings`; return original image with applied=False if unsafe."""
        h, w = image_rgb.shape[:2]
        if not target_findings or h < 16 or w < 16:
            return image_rgb.copy(), None, False, {"reason": "no_targets_or_too_small"}

        boxes_px = [f.bbox.to_pixels(w, h) for f in target_findings]
        subj_cx, subj_cy = self._subject_centroid(image_rgb, boxes_px)
        orig_area = float(h * w)
        orig_aspect = w / float(h)

        # Build candidate single-edge and combined crops that remove all target boxes
        # For each box, removing it from one edge gives a constraint on that edge.
        candidates: List[Tuple[str, Tuple[int, int, int, int]]] = []
        # Strategy A: Pure single-side trims for all target boxes together
        left_trim = max(min(w - 16, x2 + self.margin_px) for x1, y1, x2, y2 in boxes_px)
        right_trim = min(max(16, x1 - self.margin_px) for x1, y1, x2, y2 in boxes_px)
        top_trim = max(min(h - 16, y2 + self.margin_px) for x1, y1, x2, y2 in boxes_px)
        bottom_trim = min(max(16, y1 - self.margin_px) for x1, y1, x2, y2 in boxes_px)

        candidates.extend(
            [
                ("trim_left", (left_trim, 0, w, h)),
                ("trim_right", (0, 0, right_trim, h)),
                ("trim_top", (0, top_trim, w, h)),
                ("trim_bottom", (0, 0, w, bottom_trim)),
            ]
        )

        # Strategy B: Greedy per-box smallest-loss edge trim (handles multiple edge cues on different sides)
        gx1, gy1, gx2, gy2 = 0, 0, w, h
        for bx1, by1, bx2, by2 in boxes_px:
            # Choose which side of the current box discards fewest pixels
            side_options = [
                ("left", (min(gx2 - 16, bx2 + self.margin_px), gy1, gx2, gy2)),
                ("right", (gx1, gy1, max(gx1 + 16, bx1 - self.margin_px), gy2)),
                ("top", (gx1, min(gy2 - 16, by2 + self.margin_px), gx2, gy2)),
                ("bottom", (gx1, gy1, gx2, max(gy1 + 16, by1 - self.margin_px))),
            ]
            best_box = max(
                side_options,
                key=lambda item: max(0, item[1][2] - item[1][0]) * max(0, item[1][3] - item[1][1]),
            )[1]
            gx1, gy1, gx2, gy2 = best_box
        candidates.append(("greedy_edge_trim", (gx1, gy1, gx2, gy2)))

        valid_best: Optional[Tuple[str, Tuple[int, int, int, int], float]] = None
        for label, (cx1, cy1, cx2, cy2) in candidates:
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                continue
            # Ensure all target boxes are excluded (overlap < 10% of box area)
            excludes_all = True
            for bx1, by1, bx2, by2 in boxes_px:
                ix1 = max(cx1, bx1)
                iy1 = max(cy1, by1)
                ix2 = min(cx2, bx2)
                iy2 = min(cy2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                b_area = max(1, (bx2 - bx1) * (by2 - by1))
                if inter / float(b_area) > 0.10:
                    excludes_all = False
                    break
            if not excludes_all:
                continue

            area_ratio = float((cx2 - cx1) * (cy2 - cy1)) / orig_area
            if area_ratio < min_area_ratio:
                continue

            new_aspect = (cx2 - cx1) / float(cy2 - cy1)
            aspect_shift = new_aspect / orig_aspect
            if aspect_shift < 0.55 or aspect_shift > 1.85:
                continue

            # Protect subject centroid with a safe inner margin
            pad_x = (cx2 - cx1) * 0.08
            pad_y = (cy2 - cy1) * 0.08
            if not (cx1 + pad_x <= subj_cx <= cx2 - pad_x and cy1 + pad_y <= subj_cy <= cy2 - pad_y):
                continue

            if valid_best is None or area_ratio > valid_best[2]:
                valid_best = (label, (cx1, cy1, cx2, cy2), area_ratio)

        if valid_best is None:
            return (
                image_rgb.copy(),
                None,
                False,
                {
                    "reason": "center_or_high_cost_privacy_rejected_crop",
                    "min_area_ratio": min_area_ratio,
                },
            )

        best_label, best_box, best_ratio = valid_best
        x1, y1, x2, y2 = best_box
        cropped = image_rgb[y1:y2, x1:x2].copy()
        return (
            cropped,
            best_box,
            True,
            {
                "strategy": best_label,
                "crop_box": list(best_box),
                "area_retained_ratio": round(best_ratio, 4),
            },
        )
