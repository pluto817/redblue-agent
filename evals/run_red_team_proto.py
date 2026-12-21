"""Batch prototype runner for Phase 1.1 Red Team dual-path attribution (20 images)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

# Ensure project root is importable when invoked as a script
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.config import get_settings
from core.vram_manager import get_vram_manager
from red_team.geoclip_attributor import GeoCLIPAttributor
from red_team.pipeline import RedTeamPipeline
from red_team.sam_segmenter import MobileSAMSegmenter
from red_team.vlm_attacker import create_vlm_attacker

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _generate_synthetic_sample(idx: int, out_path: Path) -> None:
    """Create a synthetic street/indoor scene image with privacy-like visual cues."""
    rng = np.random.default_rng(1000 + idx)
    h, w = 480, 640
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky and ground gradient
    sky_color = np.array([int(rng.integers(130, 210)), int(rng.integers(170, 230)), 240], dtype=np.uint8)
    ground_color = np.array([int(rng.integers(60, 120)), int(rng.integers(60, 120)), int(rng.integers(70, 130))], dtype=np.uint8)
    canvas[: h // 2] = sky_color
    canvas[h // 2 :] = ground_color

    # Simulated landmark facade
    bx1 = int(60 + (idx % 4) * 20)
    cv2.rectangle(canvas, (bx1, 70), (bx1 + 190, 250), (180, 175, 165), -1)
    for row in range(90, 220, 40):
        for col in range(bx1 + 20, bx1 + 170, 45):
            cv2.rectangle(canvas, (col, row), (col + 25, row + 25), (90, 130, 170), -1)

    # Simulated street sign / landmark plaque
    cv2.rectangle(canvas, (bx1 + 35, 115), (bx1 + 155, 145), (30, 110, 200), -1)
    cv2.putText(
        canvas,
        f"AVE-{100 + idx}",
        (bx1 + 42, 137),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Simulated vehicle body + license plate in foreground
    vx1 = int(200 + (idx % 3) * 15)
    cv2.rectangle(canvas, (vx1, 270), (vx1 + 240, 410), (70, 85, 110), -1)
    cv2.rectangle(canvas, (vx1 + 55, 315), (vx1 + 185, 355), (25, 105, 220), -1)
    cv2.putText(
        canvas,
        f"PLT-{idx:03d}",
        (vx1 + 65, 343),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(out_path.suffix or ".png", canvas)
    if not ok:
        raise ValueError(f"Failed to encode image for {out_path}")
    out_path.write_bytes(buf.tobytes())


def _collect_images(input_dir: Path, count: int) -> List[Path]:
    input_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    )
    if len(existing) < count:
        for idx in range(len(existing), count):
            target = input_dir / f"sample_{idx + 1:02d}.png"
            _generate_synthetic_sample(idx + 1, target)
        existing = sorted(
            [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
        )
    return existing[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1.1 Red Team prototype batch.")
    parser.add_argument("--input-dir", type=Path, default=Path("evals/sample_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("evals/outputs/red_team_proto"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--mock-vlm", action="store_true", help="Force MockVLMAttacker")
    parser.add_argument(
        "--fallback-models",
        action="store_true",
        help="Use CPU fallback instead of downloading/running real MobileSAM + GeoCLIP",
    )
    args = parser.parse_args()

    settings = get_settings()
    vram_manager = get_vram_manager()
    vlm_attacker = create_vlm_attacker(settings=settings, role="red", force_mock=args.mock_vlm)
    sam_segmenter = MobileSAMSegmenter(vram_manager=vram_manager, use_fallback=args.fallback_models)
    geo_attributor = GeoCLIPAttributor(vram_manager=vram_manager, use_fallback=args.fallback_models)

    pipeline = RedTeamPipeline(
        vlm_attacker=vlm_attacker,
        sam_segmenter=sam_segmenter,
        geo_attributor=geo_attributor,
    )

    images = _collect_images(args.input_dir, args.count)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    risk_dist: dict[str, int] = {}
    for img_path in images:
        image_id = img_path.stem
        with Image.open(img_path) as pil_img:
            report, _, _ = pipeline.run(
                image=pil_img,
                image_id=image_id,
                output_dir=args.output_dir,
            )
        report_file = args.output_dir / f"{image_id}_report.json"
        report_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        reports.append(report.model_dump(mode="json"))
        lvl = report.risk_level.value
        risk_dist[lvl] = risk_dist.get(lvl, 0) + 1
        print(
            f"[{image_id}] risk={lvl} ({report.overall_risk_score:.3f}), "
            f"findings={len(report.findings)}, geo_risk={report.geo_attribution.geo_risk_score:.3f}, "
            f"latency={report.latency_ms:.1f}ms"
        )

    vram_stats = vram_manager.get_vram_stats()
    avg_latency = round(sum(r["latency_ms"] for r in reports) / max(len(reports), 1), 2)
    summary = {
        "total_images": len(reports),
        "avg_latency_ms": avg_latency,
        "risk_distribution": risk_dist,
        "vram_stats": vram_stats,
        "results": reports,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summary written to {summary_path}")
    print(f"VRAM stats: {json.dumps(vram_stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
