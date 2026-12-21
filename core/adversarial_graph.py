"""LangGraph closed-loop Red-Blue adversarial state machine with round limits and SSE hooks."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict

import cv2
import numpy as np
from PIL import Image
from langgraph.graph import END, START, StateGraph

from blue_team.toolbox import BlueTeamToolbox, _save_compare_image, _write_image_unicode
from core.policy_loader import load_policy
from core.safety_guard import (
    compute_exposure_clip_ratio,
    compute_max_sharpness_retention,
    detect_prompt_injection,
)
from core.schemas import (
    AdversarialResult,
    AdversarialRoundRecord,
    BlueTeamReport,
    EditRecipeStep,
    GeoAttribution,
    JudgeLayerTrace,
    PolicyPreset,
    PrivacyFinding,
    RedTeamReport,
)
from core.vram_manager import VRAMManager, get_vram_manager
from red_team.pipeline import RedTeamPipeline, _classify_risk_level
from red_team.retest_verifier import HeterogeneousRetester
from red_team.vlm_attacker import OpenAICompatibleVLMAttacker

EventSink = Callable[[str, Dict[str, Any]], None]


class AdversarialState(TypedDict, total=False):
    session_id: str
    image_id: str
    policy: PolicyPreset
    max_rounds: int
    round_index: int
    original_image: Image.Image
    current_image: Image.Image
    output_dir: Optional[Path]
    event_sink: Optional[EventSink]
    started_at: float

    # Per-round working state
    current_red_report: Optional[RedTeamReport]
    current_per_masks: List[np.ndarray]
    current_heatmap: Optional[np.ndarray]
    initial_heatmap: Optional[np.ndarray]
    current_blue_report: Optional[BlueTeamReport]
    current_retest_report: Optional[RedTeamReport]
    last_retest_findings: List[PrivacyFinding]
    last_retest_heatmap: Optional[np.ndarray]

    # Accumulated history & final state
    rounds: List[AdversarialRoundRecord]
    status: str
    retest_passed: bool
    next_route: str
    result: Optional[AdversarialResult]

    # Hierarchical judge, rollback, non-destructive recipe & safety guard state
    enable_l1_fast_pass: bool
    force_l1_on_mock: bool
    enable_best_rollback: bool
    enable_anti_hallucination: bool
    edit_recipe: List[EditRecipeStep]
    judge_trace: List[JudgeLayerTrace]
    vlm_calls: int
    injection_blocked: bool
    injection_reason: str
    best_score: float
    best_round_index: int
    best_image: Optional[Image.Image]


def _emit_event(state: AdversarialState, event_type: str, payload: Dict[str, Any]) -> None:
    sink = state.get("event_sink")
    if sink is not None:
        sink(event_type, payload)


def _passes_policy(report: RedTeamReport, policy: PolicyPreset) -> tuple[bool, str]:
    max_finding = max((f.risk_score for f in report.findings), default=0.0)
    risk_ok = report.overall_risk_score < policy.risk_threshold
    geo_ok = report.geo_attribution.geo_risk_score < policy.geo_risk_threshold
    finding_ok = max_finding < max(policy.risk_threshold + 0.15, 0.55)
    if risk_ok and geo_ok and finding_ok:
        return True, (
            f"risk={report.overall_risk_score:.3f}<{policy.risk_threshold:.2f}, "
            f"geo={report.geo_attribution.geo_risk_score:.3f}<{policy.geo_risk_threshold:.2f}"
        )
    reasons: List[str] = []
    if not risk_ok:
        reasons.append(f"overall_risk={report.overall_risk_score:.3f}>={policy.risk_threshold:.2f}")
    if not geo_ok:
        reasons.append(f"geo_risk={report.geo_attribution.geo_risk_score:.3f}>={policy.geo_risk_threshold:.2f}")
    if not finding_ok:
        reasons.append(f"max_finding={max_finding:.3f}")
    return False, "; ".join(reasons)


class AdversarialOrchestrator:
    """Orchestrates multi-round Red Team -> Blue Team -> Heterogeneous Retest closed loop."""

    def __init__(
        self,
        red_pipeline: Optional[RedTeamPipeline] = None,
        blue_toolbox: Optional[BlueTeamToolbox] = None,
        retester: Optional[HeterogeneousRetester] = None,
        vram_manager: Optional[VRAMManager] = None,
        use_mock: bool = False,
        use_fallback_models: bool = False,
    ) -> None:
        self.vram_manager = vram_manager or get_vram_manager()
        self.use_mock = use_mock
        self.use_fallback_models = use_fallback_models

        if red_pipeline is not None:
            self.red_pipeline = red_pipeline
        else:
            from red_team.geoclip_attributor import GeoCLIPAttributor
            from red_team.sam_segmenter import MobileSAMSegmenter
            from red_team.vlm_attacker import create_vlm_attacker

            self.red_pipeline = RedTeamPipeline(
                vlm_attacker=create_vlm_attacker(role="red", force_mock=use_mock),
                sam_segmenter=MobileSAMSegmenter(
                    vram_manager=self.vram_manager, use_fallback=use_fallback_models
                ),
                geo_attributor=GeoCLIPAttributor(
                    vram_manager=self.vram_manager, use_fallback=use_fallback_models
                ),
            )

        self.blue_toolbox = blue_toolbox or BlueTeamToolbox(
            vram_manager=self.vram_manager, use_fallback=use_fallback_models
        )

        if retester is not None:
            self.retester = retester
        else:
            self.retester = HeterogeneousRetester(
                sam_segmenter=self.red_pipeline.sam_segmenter,
                geo_attributor=self.red_pipeline.geo_attributor,
                force_mock=use_mock,
            )

        self._graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AdversarialState)
        workflow.add_node("red_attack", self._node_red_attack)
        workflow.add_node("blue_defend", self._node_blue_defend)
        workflow.add_node("hetero_retest", self._node_hetero_retest)
        workflow.add_node("finalize", self._node_finalize)

        workflow.add_edge(START, "red_attack")
        workflow.add_conditional_edges(
            "red_attack",
            self._route_after_red_attack,
            {
                "blue_defend": "blue_defend",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("blue_defend", "hetero_retest")
        workflow.add_conditional_edges(
            "hetero_retest",
            self._route_after_retest,
            {
                "continue": "red_attack",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("finalize", END)
        return workflow.compile()

    def _node_red_attack(self, state: AdversarialState) -> Dict[str, Any]:
        round_idx = state["round_index"]
        policy = state["policy"]
        image_id = state["image_id"]
        current_img = state["current_image"]
        output_dir = state.get("output_dir")
        round_dir = (output_dir / f"round_{round_idx}") if output_dir else None

        rgb_pil = current_img.convert("RGB")
        image_rgb = np.asarray(rgb_pil, dtype=np.uint8)
        h, w = image_rgb.shape[:2]
        dilation = policy.dilation_px + max(0, (round_idx - 1) * 3)

        vlm_calls = int(state.get("vlm_calls", 0))
        if round_idx == 1 or not state.get("last_retest_findings"):
            # Full Red Team dual-path attribution
            t0 = time.perf_counter()
            findings, _ = self.red_pipeline.vlm_attacker.analyze(rgb_pil)
            vlm_calls += 1
            bboxes_px = [f.bbox.to_pixels(w, h) for f in findings]
            per_masks, merged_mask = self.red_pipeline.sam_segmenter.segment_boxes(
                image_rgb, bboxes_px, dilation_px=dilation
            )
            total_pixels = float(max(1, h * w))
            for finding, m in zip(findings, per_masks):
                finding.mask_area_ratio = round(float(np.count_nonzero(m)) / total_pixels, 6)

            geo_attr, geo_heatmap = self.red_pipeline.geo_attributor.attribute(
                rgb_pil, top_k=5, grid_size=4
            )
            semantic_map = self.red_pipeline._build_semantic_heatmap(h, w, per_masks, findings)
            geo_weighted = np.clip(geo_heatmap * max(geo_attr.geo_risk_score, 0.25), 0.0, 1.0)
            fused_heatmap = np.clip(0.65 * semantic_map + 0.35 * geo_weighted, 0.0, 1.0)
            max_semantic = max((f.risk_score for f in findings), default=0.0)
            overall_risk = float(np.clip(0.7 * max_semantic + 0.3 * geo_attr.geo_risk_score, 0.0, 1.0))

            artifacts: Dict[str, str] = {}
            if round_dir is not None:
                artifacts = self.red_pipeline._render_artifacts(
                    image_rgb=image_rgb,
                    fused_heatmap=fused_heatmap,
                    merged_mask=merged_mask,
                    findings=findings,
                    output_dir=round_dir,
                    image_id=f"{image_id}_r{round_idx}",
                )

            red_report = RedTeamReport(
                image_id=image_id,
                image_width=w,
                image_height=h,
                findings=findings,
                geo_attribution=geo_attr,
                overall_risk_score=round(overall_risk, 4),
                risk_level=_classify_risk_level(overall_risk),
                vlm_model=self.red_pipeline.vlm_attacker.model_name,
                sam_used=not self.red_pipeline.sam_segmenter.use_fallback,
                geoclip_used=not self.red_pipeline.geo_attributor.use_fallback,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                artifacts=artifacts,
            )
        else:
            # Subsequent round: reuse residual findings from heterogeneous retest and re-segment
            prev_retest = state["current_retest_report"]
            findings = list(state.get("last_retest_findings", []))
            bboxes_px = [f.bbox.to_pixels(w, h) for f in findings]
            per_masks, merged_mask = self.red_pipeline.sam_segmenter.segment_boxes(
                image_rgb, bboxes_px, dilation_px=dilation
            )
            total_pixels = float(max(1, h * w))
            for finding, m in zip(findings, per_masks):
                finding.mask_area_ratio = round(float(np.count_nonzero(m)) / total_pixels, 6)
            fused_heatmap = (
                state.get("last_retest_heatmap")
                if state.get("last_retest_heatmap") is not None
                else np.zeros((h, w), dtype=np.float32)
            )
            red_report = prev_retest.model_copy(update={"findings": findings}) if prev_retest else RedTeamReport(
                image_id=image_id,
                image_width=w,
                image_height=h,
                findings=findings,
                geo_attribution=state["rounds"][-1].red_report.geo_attribution,
                overall_risk_score=0.0,
                risk_level=_classify_risk_level(0.0),
                vlm_model=self.red_pipeline.vlm_attacker.model_name,
            )

        self.vram_manager.offload_stage("red_team")

        passed, reason = _passes_policy(red_report, policy)
        needs_defense = (round_idx == 1 and not passed) or (round_idx > 1 and not passed)

        _emit_event(
            state,
            "red_attack",
            {
                "round_index": round_idx,
                "overall_risk_score": red_report.overall_risk_score,
                "risk_level": red_report.risk_level.value,
                "geo_risk_score": red_report.geo_attribution.geo_risk_score,
                "findings_count": len(red_report.findings),
                "needs_defense": needs_defense,
                "findings": [
                    {
                        "finding_id": f.finding_id,
                        "category": f.category.value,
                        "label": f.label,
                        "risk_score": f.risk_score,
                        "reason": f.reason,
                        "bbox": f.bbox.model_dump(mode="json"),
                    }
                    for f in red_report.findings
                ],
            },
        )

        initial_heatmap = state.get("initial_heatmap")
        if round_idx == 1 and initial_heatmap is None:
            initial_heatmap = fused_heatmap

        if not needs_defense:
            rounds = list(state.get("rounds", []))
            rounds.append(
                AdversarialRoundRecord(
                    round_index=round_idx,
                    red_report=red_report,
                    decision="no_risk",
                    decision_reason=reason,
                )
            )
            return {
                "current_red_report": red_report,
                "current_per_masks": per_masks,
                "current_heatmap": fused_heatmap,
                "initial_heatmap": initial_heatmap,
                "rounds": rounds,
                "status": "no_risk" if round_idx == 1 else "passed",
                "retest_passed": True,
                "next_route": "finalize",
                "vlm_calls": vlm_calls,
            }

        return {
            "current_red_report": red_report,
            "current_per_masks": per_masks,
            "current_heatmap": fused_heatmap,
            "initial_heatmap": initial_heatmap,
            "next_route": "blue_defend",
            "vlm_calls": vlm_calls,
        }

    @staticmethod
    def _route_after_red_attack(state: AdversarialState) -> str:
        return state.get("next_route", "blue_defend")

    def _node_blue_defend(self, state: AdversarialState) -> Dict[str, Any]:
        round_idx = state["round_index"]
        policy = state["policy"]
        red_report = state["current_red_report"]
        per_masks = state.get("current_per_masks", [])
        output_dir = state.get("output_dir")
        round_dir = (output_dir / f"round_{round_idx}") if output_dir else None

        sanitized_img, blue_report = self.blue_toolbox.defend(
            image=state["current_image"],
            findings=red_report.findings if red_report else [],
            per_masks=per_masks,
            policy=policy,
            round_index=round_idx,
            image_id=state["image_id"],
            output_dir=round_dir,
        )
        self.vram_manager.offload_stage("blue_team")

        _emit_event(
            state,
            "blue_defend",
            {
                "round_index": round_idx,
                "operations": [
                    {
                        "action": op.action.value,
                        "backend": op.backend,
                        "applied": op.applied,
                        "targets": len(op.target_finding_ids),
                    }
                    for op in blue_report.operations
                ],
                "quality": blue_report.quality.model_dump(mode="json"),
            },
        )
        recipe = list(state.get("edit_recipe", []))
        for op in blue_report.operations:
            if op.applied:
                recipe.append(
                    EditRecipeStep(
                        round_index=round_idx,
                        step_index=len(recipe) + 1,
                        action=op.action.value,
                        backend=op.backend,
                        target_finding_ids=list(op.target_finding_ids),
                        params=dict(op.params),
                        ssim_full=blue_report.quality.ssim_full,
                        ssim_background=blue_report.quality.ssim_background,
                    )
                )

        return {
            "current_image": sanitized_img,
            "current_blue_report": blue_report,
            "edit_recipe": recipe,
        }

    def _node_hetero_retest(self, state: AdversarialState) -> Dict[str, Any]:
        round_idx = state["round_index"]
        max_rounds = state["max_rounds"]
        policy = state["policy"]
        output_dir = state.get("output_dir")
        round_dir = (output_dir / f"round_{round_idx}") if output_dir else None
        red_report = state["current_red_report"]
        blue_report = state.get("current_blue_report")
        judge_trace = list(state.get("judge_trace", []))
        vlm_calls = int(state.get("vlm_calls", 0))

        # --- Layer 1: Zero-cost deterministic guardrail (sharpness retention + exposure + SSIM) ---
        orig_rgb = np.asarray(state["original_image"].convert("RGB"), dtype=np.uint8)
        cur_rgb = np.asarray(state["current_image"].convert("RGB"), dtype=np.uint8)
        max_ret = compute_max_sharpness_retention(
            orig_rgb, cur_rgb, red_report.findings if red_report else []
        )
        u0, o0 = compute_exposure_clip_ratio(orig_rgb)
        u1, o1 = compute_exposure_clip_ratio(cur_rgb)
        clip_delta = round((u1 + o1) - (u0 + o0), 4)
        ssim_bg = blue_report.quality.ssim_background if blue_report else 1.0

        can_l1_fast = bool(state.get("enable_l1_fast_pass", True)) and (
            isinstance(self.retester.retest_vlm, OpenAICompatibleVLMAttacker)
            or bool(state.get("force_l1_on_mock", False))
        )
        l1_fast_passed = (
            can_l1_fast
            and bool(red_report and red_report.findings)
            and max_ret < 0.22
            and ssim_bg >= policy.min_background_ssim
            and clip_delta <= 0.08
        )

        if l1_fast_passed:
            # Skip L3 VLM call: residual sharp detail vanished cleanly while preserving background quality
            est_risk = round(float(np.clip((red_report.overall_risk_score if red_report else 0.2) * (0.08 + 0.5 * max_ret), 0.01, 0.20)), 4)
            retest_report = RedTeamReport(
                image_id=state["image_id"],
                image_width=cur_rgb.shape[1],
                image_height=cur_rgb.shape[0],
                findings=[],
                geo_attribution=GeoAttribution(geo_risk_score=0.05, entropy=1.5, summary="L1 deterministic fast-pass."),
                overall_risk_score=est_risk,
                risk_level=_classify_risk_level(est_risk),
                vlm_model=f"L1-deterministic(skipped:{self.retester.retest_vlm.model_name})",
                sam_used=False,
                geoclip_used=False,
                latency_ms=1.0,
            )
            retest_heatmap = np.zeros(cur_rgb.shape[:2], dtype=np.float32)
            judge_trace.append(
                JudgeLayerTrace(
                    round_index=round_idx,
                    layer="L1_deterministic",
                    decision="fast_pass",
                    reason=f"max_retention={max_ret:.3f}<0.22, ssim_bg={ssim_bg:.3f}, clip_delta={clip_delta:+.3f}",
                    max_sharpness_retention=max_ret,
                    exposure_clip_delta=clip_delta,
                    vlm_skipped=True,
                )
            )
        else:
            judge_trace.append(
                JudgeLayerTrace(
                    round_index=round_idx,
                    layer="L1_deterministic",
                    decision="escalate_to_L3",
                    reason=f"max_retention={max_ret:.3f}, ssim_bg={ssim_bg:.3f}, clip_delta={clip_delta:+.3f}",
                    max_sharpness_retention=max_ret,
                    exposure_clip_delta=clip_delta,
                    vlm_skipped=False,
                )
            )
            # --- Layer 3: Independent heterogeneous VLM + GeoCLIP deep retest ---
            retest_report, _, retest_heatmap = self.retester.retest(
                sanitized_image=state["current_image"],
                original_image=state["original_image"],
                previous_findings=red_report.findings if red_report else [],
                image_id=state["image_id"],
                round_index=round_idx,
                output_dir=round_dir,
                dilation_px=policy.dilation_px,
                enable_anti_hallucination=bool(state.get("enable_anti_hallucination", True)),
            )
            vlm_calls += 1
            self.vram_manager.offload_stage("red_team")
            judge_trace.append(
                JudgeLayerTrace(
                    round_index=round_idx,
                    layer="L3_hetero_vlm",
                    decision="audited",
                    reason=f"model={retest_report.vlm_model}, risk={retest_report.overall_risk_score:.3f}, findings={len(retest_report.findings)}",
                    max_sharpness_retention=max_ret,
                    vlm_skipped=False,
                )
            )

        _emit_event(
            state,
            "hetero_retest",
            {
                "round_index": round_idx,
                "vlm_model": retest_report.vlm_model,
                "overall_risk_score": retest_report.overall_risk_score,
                "risk_level": retest_report.risk_level.value,
                "geo_risk_score": retest_report.geo_attribution.geo_risk_score,
                "findings_count": len(retest_report.findings),
                "vlm_skipped": l1_fast_passed,
                "max_sharpness_retention": max_ret,
            },
        )

        # --- Layer 2: Best-so-far snapshot tracking & stagnation early-stop ---
        composite_score = (1.0 - retest_report.overall_risk_score) * 0.65 + ssim_bg * 0.35
        best_score = float(state.get("best_score", -1.0))
        best_round_index = int(state.get("best_round_index", round_idx))
        best_image = state.get("best_image")
        if composite_score >= best_score or best_image is None:
            best_score = composite_score
            best_round_index = round_idx
            best_image = state["current_image"].copy()

        prev_retest = state.get("current_retest_report")
        stagnated = (
            bool(state.get("enable_best_rollback", True))
            and round_idx >= 2
            and prev_retest is not None
            and (prev_retest.overall_risk_score - retest_report.overall_risk_score) < 0.015
            and (
                isinstance(self.retester.retest_vlm, OpenAICompatibleVLMAttacker)
                or bool(state.get("force_l1_on_mock", False))
            )
        )

        passed, reason = _passes_policy(retest_report, policy)
        if passed:
            decision = "passed"
            next_route = "finalize"
            next_round = round_idx
            final_status = "passed"
            retest_passed = True
        elif stagnated:
            decision = "early_stop_stagnated"
            reason = f"{reason}; L2 early-stop (risk delta < 0.015)"
            next_route = "finalize"
            next_round = round_idx
            final_status = "early_stop_stagnated"
            retest_passed = False
            judge_trace.append(
                JudgeLayerTrace(
                    round_index=round_idx,
                    layer="L2_early_stop",
                    decision="early_stop",
                    reason="Consecutive round risk improvement < 0.015; halting to avoid wasted tokens.",
                )
            )
        elif round_idx >= max_rounds:
            decision = "max_rounds_reached"
            next_route = "finalize"
            next_round = round_idx
            final_status = "max_rounds_reached"
            retest_passed = False
        else:
            decision = "escalate_next_round"
            next_route = "continue"
            next_round = round_idx + 1
            final_status = "running"
            retest_passed = False

        rounds = list(state.get("rounds", []))
        rounds.append(
            AdversarialRoundRecord(
                round_index=round_idx,
                red_report=red_report,
                blue_report=state.get("current_blue_report"),
                retest_report=retest_report,
                decision=decision,
                decision_reason=reason,
            )
        )

        _emit_event(
            state,
            "round_decision",
            {
                "round_index": round_idx,
                "decision": decision,
                "reason": reason,
                "retest_passed": retest_passed,
            },
        )

        return {
            "rounds": rounds,
            "round_index": next_round,
            "current_retest_report": retest_report,
            "last_retest_findings": list(retest_report.findings),
            "last_retest_heatmap": retest_heatmap,
            "current_heatmap": retest_heatmap,
            "status": final_status,
            "retest_passed": retest_passed,
            "next_route": next_route,
            "judge_trace": judge_trace,
            "vlm_calls": vlm_calls,
            "best_score": best_score,
            "best_round_index": best_round_index,
            "best_image": best_image,
        }

    @staticmethod
    def _route_after_retest(state: AdversarialState) -> str:
        return state.get("next_route", "finalize")

    def _node_finalize(self, state: AdversarialState) -> Dict[str, Any]:
        rounds = state.get("rounds", [])
        first_red = rounds[0].red_report if rounds else state["current_red_report"]
        initial_risk = first_red.overall_risk_score if first_red else 0.0

        last_round = rounds[-1] if rounds else None
        if last_round and last_round.retest_report is not None:
            final_risk = last_round.retest_report.overall_risk_score
        elif last_round is not None:
            final_risk = last_round.red_report.overall_risk_score
        else:
            final_risk = initial_risk

        final_quality = last_round.blue_report.quality if (last_round and last_round.blue_report) else None
        status = state.get("status", "passed")
        retest_passed = bool(state.get("retest_passed", False))

        # Best-so-far rollback if final round degraded relative to an earlier snapshot
        final_pil = state["current_image"]
        best_round_index = int(state.get("best_round_index", last_round.round_index if last_round else 1))
        best_image = state.get("best_image")
        rolled_back = False
        if (
            bool(state.get("enable_best_rollback", True))
            and best_image is not None
            and last_round is not None
            and best_round_index != last_round.round_index
        ):
            final_pil = best_image
            rolled_back = True
            matched = next((r for r in rounds if r.round_index == best_round_index), None)
            if matched and matched.retest_report is not None:
                final_risk = matched.retest_report.overall_risk_score
            if matched and matched.blue_report is not None:
                final_quality = matched.blue_report.quality

        artifacts: Dict[str, str] = {}
        output_dir = state.get("output_dir")
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            orig_rgb = np.asarray(state["original_image"].convert("RGB"), dtype=np.uint8)
            final_rgb = np.asarray(final_pil.convert("RGB"), dtype=np.uint8)

            final_img_path = output_dir / "final_sanitized.png"
            compare_path = output_dir / "final_compare.png"
            _write_image_unicode(final_img_path, cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
            _save_compare_image(orig_rgb, final_rgb, compare_path)
            artifacts["final_sanitized"] = str(final_img_path)
            artifacts["final_compare"] = str(compare_path)

            heatmap = state.get("current_heatmap")
            if heatmap is not None:
                heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
                heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
                heat_path = output_dir / "final_heatmap.png"
                overlay_bgr = cv2.addWeighted(
                    cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR), 0.6, heat_bgr, 0.4, 0.0
                )
                overlay_path = output_dir / "final_overlay.png"
                _write_image_unicode(heat_path, heat_bgr)
                _write_image_unicode(overlay_path, overlay_bgr)
                artifacts["final_heatmap"] = str(heat_path)
                artifacts["final_overlay"] = str(overlay_path)

            init_heatmap = state.get("initial_heatmap")
            if init_heatmap is not None:
                init_u8 = np.clip(init_heatmap * 255.0, 0, 255).astype(np.uint8)
                init_bgr = cv2.applyColorMap(init_u8, cv2.COLORMAP_JET)
                # Transparent alpha proportional to risk intensity for clean mobile overlay
                alpha = np.where(init_u8 < 20, 0, np.clip(init_u8.astype(np.int32) * 210 // 255, 0, 210)).astype(np.uint8)
                init_bgra = np.dstack([init_bgr, alpha])
                init_heat_path = output_dir / "initial_heatmap.png"
                _write_image_unicode(init_heat_path, init_bgra)
                artifacts["initial_heatmap"] = str(init_heat_path)

        total_latency = round((time.perf_counter() - state["started_at"]) * 1000.0, 2)
        result = AdversarialResult(
            session_id=state["session_id"],
            image_id=state["image_id"],
            policy_id=state["policy"].policy_id,
            status=status,
            total_rounds=max(1, len(rounds)),
            initial_risk_score=round(initial_risk, 4),
            final_risk_score=round(final_risk, 4),
            risk_reduction=round(initial_risk - final_risk, 4),
            retest_passed=retest_passed,
            final_quality=final_quality,
            rounds=rounds,
            total_latency_ms=total_latency,
            artifacts=artifacts,
            edit_recipe=list(state.get("edit_recipe", [])),
            judge_trace=list(state.get("judge_trace", [])),
            best_round_index=best_round_index,
            rolled_back_to_best=rolled_back,
            vlm_calls=int(state.get("vlm_calls", 0)),
            injection_blocked=bool(state.get("injection_blocked", False)),
            injection_reason=str(state.get("injection_reason", "")),
        )

        if output_dir is not None:
            result_path = output_dir / "result.json"
            result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            result.artifacts["result_json"] = str(result_path)

        _emit_event(
            state,
            "completed",
            {
                "session_id": result.session_id,
                "status": result.status,
                "total_rounds": result.total_rounds,
                "initial_risk_score": result.initial_risk_score,
                "final_risk_score": result.final_risk_score,
                "risk_reduction": result.risk_reduction,
                "retest_passed": result.retest_passed,
            },
        )
        return {"result": result}

    def run(
        self,
        image: Image.Image,
        image_id: str = "sample",
        policy_id: str = "social_share",
        max_rounds: Optional[int] = None,
        output_dir: Optional[Path] = None,
        session_id: Optional[str] = None,
        event_sink: Optional[EventSink] = None,
        user_instruction: str = "",
        enable_l1_fast_pass: bool = True,
        force_l1_on_mock: bool = False,
        enable_best_rollback: bool = True,
        enable_anti_hallucination: bool = True,
    ) -> AdversarialResult:
        """Execute the complete LangGraph Red-Blue closed loop and return AdversarialResult."""
        policy = load_policy(policy_id)
        effective_max_rounds = max_rounds if max_rounds is not None else policy.max_rounds
        effective_max_rounds = max(1, min(20, int(effective_max_rounds)))

        injection_blocked, injection_reason = detect_prompt_injection(user_instruction)

        sid = session_id or uuid.uuid4().hex[:12]
        rgb_img = image.convert("RGB")
        init_state: AdversarialState = {
            "session_id": sid,
            "image_id": image_id,
            "policy": policy,
            "max_rounds": effective_max_rounds,
            "round_index": 1,
            "original_image": rgb_img,
            "current_image": rgb_img.copy(),
            "output_dir": output_dir,
            "event_sink": event_sink,
            "started_at": time.perf_counter(),
            "rounds": [],
            "status": "running",
            "retest_passed": False,
            "enable_l1_fast_pass": enable_l1_fast_pass,
            "force_l1_on_mock": force_l1_on_mock,
            "enable_best_rollback": enable_best_rollback,
            "enable_anti_hallucination": enable_anti_hallucination,
            "edit_recipe": [],
            "judge_trace": [],
            "vlm_calls": 0,
            "injection_blocked": injection_blocked,
            "injection_reason": injection_reason,
            "best_score": -1.0,
            "best_round_index": 1,
            "best_image": None,
        }

        _emit_event(
            init_state,
            "session_started",
            {
                "session_id": sid,
                "image_id": image_id,
                "policy_id": policy.policy_id,
                "max_rounds": effective_max_rounds,
                "injection_blocked": injection_blocked,
            },
        )
        if injection_blocked:
            _emit_event(
                init_state,
                "security_guard",
                {
                    "session_id": sid,
                    "blocked": True,
                    "reason": injection_reason,
                },
            )

        final_state = self._graph.invoke(
            init_state,
            config={"recursion_limit": effective_max_rounds * 6 + 6},
        )
        return final_state["result"]
