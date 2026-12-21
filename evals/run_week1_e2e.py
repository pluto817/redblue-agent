"""End-to-end Week 1 verification across all 3 built-in compliance policies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.adversarial_graph import AdversarialOrchestrator
from core.policy_loader import list_policies
from evals.run_red_team_proto import _generate_synthetic_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 1 closed-loop Red-Blue E2E check.")
    parser.add_argument("--output-dir", type=Path, default=Path("evals/outputs/week1_e2e"))
    parser.add_argument("--mock-vlm", action="store_true", help="Force offline Mock VLMs")
    parser.add_argument(
        "--fallback-models",
        action="store_true",
        help="Use CPU fallback operators instead of downloading weights",
    )
    args = parser.parse_args()

    sample_path = args.output_dir / "input_sample.png"
    _generate_synthetic_sample(1, sample_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    orchestrator = AdversarialOrchestrator(
        use_mock=args.mock_vlm,
        use_fallback_models=args.fallback_models,
    )

    summaries = []
    with Image.open(sample_path) as img:
        for policy in list_policies():
            policy_out = args.output_dir / policy.policy_id
            result = orchestrator.run(
                image=img,
                image_id="week1_demo",
                policy_id=policy.policy_id,
                output_dir=policy_out,
            )
            summaries.append(
                {
                    "policy_id": policy.policy_id,
                    "policy_name": policy.name,
                    "status": result.status,
                    "total_rounds": result.total_rounds,
                    "initial_risk_score": result.initial_risk_score,
                    "final_risk_score": result.final_risk_score,
                    "risk_reduction": result.risk_reduction,
                    "retest_passed": result.retest_passed,
                    "final_quality": result.final_quality.model_dump(mode="json")
                    if result.final_quality
                    else None,
                    "artifacts": result.artifacts,
                }
            )
            print(
                f"[{policy.policy_id}] status={result.status} rounds={result.total_rounds} "
                f"risk: {result.initial_risk_score:.3f} -> {result.final_risk_score:.3f} "
                f"ssim={result.final_quality.ssim_full if result.final_quality else 'N/A'}"
            )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"E2E summary saved to {summary_path}")


if __name__ == "__main__":
    main()
