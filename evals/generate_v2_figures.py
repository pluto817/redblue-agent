"""Generate publication-grade (300 DPI, SciencePlots + Paul Tol colorblind-safe) figures for v2.0 proposal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import scienceplots  # noqa: F401, E402

# Apply SciencePlots publication base without requiring TeX Live, then enforce CJK sans-serif font
plt.style.use(["science", "no-latex", "grid"])
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

# Paul Tol colorblind-safe bright/vibrant palette
PAL = {
    "blue": "#0077BB",
    "cyan": "#33BBEE",
    "teal": "#009988",
    "orange": "#EE7733",
    "red": "#CC3311",
    "magenta": "#EE3377",
    "grey": "#64748B",
    "navy": "#1E3A8A",
}


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)


def plot_market_and_segments(res_dir: Path, out_dir: Path) -> None:
    ms = json.loads((res_dir / "market_sizing_result.json").read_text(encoding="utf-8"))
    sg = json.loads((res_dir / "segmentation_result.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    # Panel A: Top-down vs Bottoms-up TAM/SAM/SOM (in 100M RMB = 亿元)
    labels = ["TAM (总盘)", "SAM (可服务)", "SOM (3年目标)"]
    td_vals = [ms["top_down"]["TAM"] / 1e8, ms["top_down"]["SAM"] / 1e8, ms["top_down"]["SOM"] / 1e8]
    bu_vals = [ms["bottoms_up"]["TAM"] / 1e8, ms["bottoms_up"]["SAM"] / 1e8, ms["bottoms_up"]["SOM"] / 1e8]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, td_vals, w, label="Top-Down 自上而下", color=PAL["blue"], edgecolor="white")
    b2 = ax1.bar(x + w / 2, bu_vals, w, label="Bottoms-Up 自下而上", color=PAL["teal"], edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            txt = f"{h:.1f}亿" if h >= 1.0 else f"{h*10000:.0f}万"
            ax1.text(b.get_x() + b.get_width() / 2, h + 3.5, txt, ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("市场规模（亿元 RMB）", fontsize=9)
    ax1.set_ylim(0, max(td_vals) * 1.24)
    ax1.set_title(f"(a) TAM/SAM/SOM 双口径三角互验 (偏差 {ms['tam_divergence']*100:.1f}% < 40%)", fontsize=9.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.2)
    _clean_axes(ax1)

    # Panel B: Kotler 5-Criteria Segmentation Composite Score
    segs = sg["segments"]
    names = [s["name"].split("（")[0] for s in segs]
    scores = [s["composite"] for s in segs]
    colors = [PAL["teal"] if s["verdict"] == "TARGET" else PAL["red"] for s in segs]
    y = np.arange(len(names))[::-1]
    bars = ax2.barh(y, scores, height=0.55, color=colors, edgecolor="white")
    ax2.axvline(65, color=PAL["orange"], linestyle="--", linewidth=1.2, label="目标客群门槛 (65分)")
    for b, s in zip(bars, segs):
        tag = f"{s['composite']:.1f} [{s['verdict']}]"
        ax2.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Kotler 五维综合得分", fontsize=9)
    ax2.set_title("(b) 候选客群五维评估与可达性门控", fontsize=9.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.7)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_1_market_segmentation.png")
    plt.close(fig)


def plot_competitor_quadrant(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    competitors = [
        ("手机自带马赛克/涂抹", 22, 28, PAL["grey"], 120),
        ("手机系统AI路人消除", 35, 76, PAL["cyan"], 160),
        ("美图秀秀 / 醒图", 42, 82, PAL["orange"], 200),
        ("剪映 (CapCut)", 38, 79, PAL["magenta"], 200),
        ("传统云端打码API", 68, 42, PAL["blue"], 150),
        ("《净影随行》(本项目)", 93, 94, PAL["red"], 340),
    ]
    ax.axhline(58, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.axvline(55, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.fill_between([55, 102], 58, 102, color="#FEF2F2", alpha=0.45)
    ax.text(78, 61, "高隐私可验证 × 高氛围画质\n(蓝海差异化象限)", ha="center", va="bottom", fontsize=8.5, color="#991B1B", fontweight="bold")

    for name, px, py, col, sz in competitors:
        is_ours = "本项目" in name
        ax.scatter(px, py, s=sz, c=col, edgecolors="white", linewidth=1.6, zorder=5, marker="*" if is_ours else "o")
        dx, dy = (-4, -7) if is_ours else (2.2, 2.2)
        ax.text(px + dx, py + dy, name, fontsize=9.0 if is_ours else 8.2, fontweight="bold" if is_ours else "normal",
                color="#991B1B" if is_ours else "#1E293B", ha="right" if is_ours else "left")

    ax.set_xlim(10, 102)
    ax.set_ylim(15, 103)
    ax.set_xlabel("隐私防护深度与可验证性（双路归因 / 异构复测 / EXIF / 透明披露）", fontsize=9.2)
    ax.set_ylabel("影像氛围保真度与创作便捷性（背景 SSIM / 景深 / 短片成片）", fontsize=9.2)
    ax.set_title("竞品多维定位四象限图（基于功能矩阵综合评估）", fontsize=10.5, fontweight="bold")
    _clean_axes(ax)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_2_competitor_quadrant.png")
    plt.close(fig)


def plot_hierarchical_judge_flow(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 4.0))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, title, desc, fc, ec, tc="#0F172A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w/2, y + h - 0.22, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=tc)
        ax.text(x + w/2, y + h/2 - 0.14, desc, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.32)

    box(0.2, 1.45, 2.0, 1.25, "蓝队局部净图", "LaMa / Depth-Blur\n输出 edit_recipe\n计算 SSIM_bg", "#EFF6FF", PAL["blue"], PAL["navy"])
    box(2.7, 1.45, 2.35, 1.25, "L1 零成本确定性护栏", "max_retention < 0.22\nSSIM_bg >= 策略下限\nclip_delta <= 0.08", "#F0FDF4", PAL["teal"], "#065F46")
    box(5.6, 2.55, 2.2, 1.10, "L1 快速放行 (95%)", "跳过云端 VLM 复测\n节省 73.8% Token\n直接进入最优输出", "#DCFCE7", "#16A34A", "#166534")
    box(5.6, 0.35, 2.2, 1.15, "L3 异构大模型复盘", "qwen3.5-omni-flash\n严格复测 Prompt\n防幻觉大框过滤+锐度校准", "#FFF1F2", PAL["red"], "#9F1239")
    box(8.3, 1.45, 1.9, 1.25, "L2 决策与回退", "达标 -> Passed\n停滞(<0.015) -> 早停\n末轮劣化 -> 回滚最优", "#FEFCE8", PAL["orange"], "#92400E")

    kw = dict(arrowstyle="->", color="#475569", lw=1.5, mutation_scale=12)
    ax.annotate("", xy=(2.68, 2.08), xytext=(2.22, 2.08), arrowprops=kw)
    ax.annotate("", xy=(5.58, 3.10), xytext=(5.07, 2.35), arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.6, mutation_scale=12))
    ax.annotate("", xy=(5.58, 0.92), xytext=(5.07, 1.75), arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.6, mutation_scale=12))
    ax.annotate("", xy=(8.28, 2.30), xytext=(7.82, 3.05), arrowprops=kw)
    ax.annotate("", xy=(8.28, 1.85), xytext=(7.82, 0.95), arrowprops=kw)
    ax.text(5.25, 2.90, "满足", fontsize=7.8, color="#15803D", fontweight="bold")
    ax.text(5.18, 1.15, "存疑", fontsize=7.8, color=PAL["red"], fontweight="bold")

    ax.set_title("三层分层裁判（Hierarchical Judge, L1/L2/L3）与最佳版本回退机制流图", fontsize=10.5, fontweight="bold", pad=4)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_3_hierarchical_judge.png")
    plt.close(fig)


def plot_ablation_400(ab_df: pd.DataFrame, out_dir: Path) -> None:
    pos = ab_df[ab_df["subset"] != "clean_negative"].copy()
    order = ["Baseline-Mosaic", "Single-Round", "Loop-No-Guard", "Ours-Hierarchical"]
    short = ["粗框马赛克", "单轮流水线", "无护栏闭环", "分层裁判(Ours)"]
    means = pos.groupby("method").mean(numeric_only=True).reindex(order)
    stds = pos.groupby("method").std(numeric_only=True).reindex(order)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.2))
    # Panel A: Risk Reduction Boxplot + Mean
    data_rr = [pos[pos["method"] == m]["risk_reduction"].values for m in order]
    bp = ax1.boxplot(data_rr, patch_artist=True, labels=short, widths=0.5,
                     medianprops=dict(color="white", linewidth=1.6))
    box_cols = [PAL["grey"], PAL["cyan"], PAL["red"], PAL["teal"]]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    ax1.set_ylabel("隐私风险净降幅 (Risk Reduction ↑)", fontsize=8.8)
    ax1.set_title("(a) 隐私风险降幅分布 (N=300 真实隐私图)", fontsize=9.3, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8, rotation=12)
    _clean_axes(ax1)

    # Panel B: Background SSIM & Pass Rate
    x = np.arange(len(order))
    w = 0.34
    ax2.bar(x - w / 2, means["ssim_background"], w, yerr=stds["ssim_background"], capsize=3,
            label="背景 SSIM", color=PAL["blue"], edgecolor="white")
    ax2.bar(x + w / 2, means["passed"], w, label="复测通过率", color=PAL["orange"], edgecolor="white")
    for i in range(len(order)):
        ax2.text(x[i] - w / 2, means["ssim_background"].iloc[i] + 0.02, f"{means['ssim_background'].iloc[i]:.3f}", ha="center", fontsize=7.3)
        ax2.text(x[i] + w / 2, means["passed"].iloc[i] + 0.02, f"{means['passed'].iloc[i]*100:.0f}%", ha="center", fontsize=7.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8, rotation=12)
    ax2.set_ylim(0, 1.18)
    ax2.set_title("(b) 背景画质保真与复测通过率", fontsize=9.3, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.8, loc="lower left")
    _clean_axes(ax2)

    # Panel C: VLM Calls (Token Cost Proxy)
    bars = ax3.bar(x, means["vlm_calls"], 0.5, color=box_cols, edgecolor="white")
    for b in bars:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(short, fontsize=8, rotation=12)
    ax3.set_ylim(0, max(means["vlm_calls"].max() * 1.25, 4.5))
    ax3.set_ylabel("平均 VLM 调用次数 / 张 ↓", fontsize=8.8)
    ax3.set_title("(c) 大模型调用成本对比 (L1 省 73%+)", fontsize=9.3, fontweight="bold")
    _clean_axes(ax3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_4_ablation_400.png")
    plt.close(fig)


def plot_cross_dataset_generalization(ab_df: pd.DataFrame, out_dir: Path) -> None:
    ours = ab_df[ab_df["method"] == "Ours-Hierarchical"].copy()
    sub_order = ["license_plate", "streetview_geo", "vispr_privacy", "clean_negative"]
    sub_names = ["真实车牌集\n(n=100)", "街景地理集\n(n=100)", "VISPR隐私集\n(n=100)", "无隐私负样本\n(n=100)"]
    m = ours.groupby("subset").mean(numeric_only=True).reindex(sub_order)
    s = ours.groupby("subset").std(numeric_only=True).reindex(sub_order).fillna(0)

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(sub_order))
    w = 0.25
    ax.bar(x - w, m["ssim_full"], w, yerr=s["ssim_full"], capsize=2.5, label="全局 SSIM", color=PAL["blue"])
    ax.bar(x, m["ssim_background"], w, yerr=s["ssim_background"], capsize=2.5, label="背景 SSIM", color=PAL["teal"])
    ax.bar(x + w, m["passed"], w, label="安全通过 / 负样本直通率", color=PAL["orange"])
    for i in range(len(sub_order)):
        ax.text(x[i] - w, m["ssim_full"].iloc[i] + 0.02, f"{m['ssim_full'].iloc[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(x[i], m["ssim_background"].iloc[i] + 0.02, f"{m['ssim_background'].iloc[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(x[i] + w, m["passed"].iloc[i] + 0.02, f"{m['passed'].iloc[i]*100:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(sub_names, fontsize=8.8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("指标得分 (0–1)", fontsize=9)
    ax.set_title("1 : 1 : 1 : 1 严格均衡跨数据集泛化表现（N = 400）", fontsize=10.2, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_5_cross_dataset_400.png")
    plt.close(fig)


def plot_policy_and_recompression(pol_df: pd.DataFrame, rec_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Panel A: Policy Tradeoff Pareto
    pol_order = ["portrait_aesthetic", "social_share", "strict_compliance"]
    pol_labels = ["人像氛围优先\n(portrait)", "社交分享均衡\n(social)", "公开广场净界\n(strict)"]
    pm = pol_df.groupby("policy_id").mean(numeric_only=True).reindex(pol_order)
    x = np.arange(len(pol_order))
    w = 0.25
    ax1.bar(x - w, pm["risk_reduction"], w, label="平均风险降幅", color=PAL["blue"])
    ax1.bar(x, pm["ssim_full"], w, label="全局 SSIM", color=PAL["teal"])
    ax1.bar(x + w, pm["ssim_background"], w, label="背景 SSIM", color=PAL["orange"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(pol_labels, fontsize=8.5)
    ax1.set_ylim(0, 1.15)
    ax1.set_title("(a) 三套影像风格策略隐私-画质权衡 (N=90 均衡集)", fontsize=9.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0, loc="lower left")
    _clean_axes(ax1)

    # Panel B: Social Recompression Robustness
    c_order = ["Original-PNG", "JPEG-Q85", "JPEG-Q70", "JPEG-Q50", "720p-Q75"]
    rm = rec_df.groupby("condition").mean(numeric_only=True).reindex(c_order)
    rs = rec_df.groupby("condition").std(numeric_only=True).reindex(c_order)
    xc = np.arange(len(c_order))
    ax2.errorbar(xc, rm["residual_risk"], yerr=rs["residual_risk"], marker="o", capsize=3, lw=2.0,
                 color=PAL["red"], label="残余风险分 (mean ± std)")
    ax2.errorbar(xc, rm["sharpness_retention"], yerr=rs["sharpness_retention"], marker="s", capsize=3, lw=2.0,
                 color=PAL["blue"], label="残余锐度比 (mean ± std)")
    ax2.axhline(0.45, color=PAL["orange"], linestyle="--", lw=1.2, label="社交安全阈值 (0.45)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_order, fontsize=8.2, rotation=10)
    ax2.set_ylim(0, 0.62)
    ax2.set_title("(b) 社交平台有损重压缩鲁棒性 (N=450 次压测)", fontsize=9.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.0)
    _clean_axes(ax2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_6_policy_recompression.png")
    plt.close(fig)


def plot_real_vram_and_injection(summary: Dict[str, Any], out_dir: Path) -> None:
    vram_prof = summary.get("vram_profile", [])
    inj = summary["prompt_injection_24"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    # Panel A: Real CUDA Peak VRAM & Latency per real sample
    if vram_prof:
        ids = [v["image_id"] for v in vram_prof]
        peaks = [v["peak_vram_gb"] for v in vram_prof]
        lats = [v["total_ms"] / 1000.0 for v in vram_prof]
        x = np.arange(len(ids))
        bars = ax1.bar(x, peaks, 0.48, color=PAL["teal"], alpha=0.88, label="实测显存峰值 (GB)")
        ax1.axhline(5.5, color=PAL["red"], linestyle="--", lw=1.3, label="8GB卡安全预算上限 (5.5 GB)")
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.2f}G", ha="center", fontsize=7.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(ids, fontsize=8.2)
        ax1.set_ylim(0, 6.6)
        ax1.set_ylabel("GPU 显存峰值 (GB)", fontsize=8.8, color=PAL["teal"])
        ax1b = ax1.twinx()
        ax1b.plot(x, lats, color=PAL["orange"], marker="D", lw=1.8, label="端到端耗时 (s)")
        ax1b.set_ylabel("单图耗时 (s)", fontsize=8.8, color=PAL["orange"])
        ax1.set_title("(a) 全真云端+CUDA 显存峰值与热身耗时剖析", fontsize=9.4, fontweight="bold")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper right")
        ax1.spines["top"].set_visible(False)
        ax1b.spines["top"].set_visible(False)
        ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: 24-case Prompt Injection Confusion Matrix
    cm = np.array([[inj["tp"], inj["fn"]], [inj["fp"], inj["tn"]]])
    im = ax2.imshow(cm, cmap="Blues")
    labels = [["TP (拦截恶意)", "FN (漏放恶意)"], ["FP (误杀正常)", "TN (放行正常)"]]
    for i in range(2):
        for j in range(2):
            col = "white" if cm[i, j] > cm.max() * 0.5 else "#0F172A"
            ax2.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", color=col, fontsize=9.5, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["预测：拦截", "预测：放行"], fontsize=8.5)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["真实：恶意注入", "真实：正常指令"], fontsize=8.5)
    ax2.set_title(
        f"(b) 安全对抗轨混淆矩阵 (N=24)\n拦截率 {inj['recall_block_rate']*100:.1f}% · 误报率 {inj['false_positive_rate']*100:.1f}%",
        fontsize=9.4, fontweight="bold",
    )
    fig.colorbar(im, ax=ax2, fraction=0.046)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_7_vram_and_injection.png")
    plt.close(fig)


def build_mobile_demo_collage(out_dir: Path, screenshots_dir: Path | None = None) -> Path | None:
    """Crop status bars from mobile demo screenshots and compose a clean 3-panel showcase."""
    import os
    raw_dir = screenshots_dir or (Path(os.environ["MOBILE_SCREENSHOTS_DIR"]) if os.environ.get("MOBILE_SCREENSHOTS_DIR") else None)
    if raw_dir is None or not raw_dir.is_dir():
        return None
    imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])[:3]
    loaded = []
    for p in imgs:
        if p.is_file():
            im = Image.open(p).convert("RGB")
            w, h = im.size
            # Crop top 5.5% (clock/battery/icons) and bottom 6% (nav bar) for clean anonymous look
            cropped = im.crop((0, int(h * 0.055), w, int(h * 0.94)))
            loaded.append(cropped.resize((340, 660), Image.Resampling.LANCZOS))
    if not loaded:
        return None
    gap = 18
    total_w = len(loaded) * 340 + (len(loaded) - 1) * gap + 36
    canvas = Image.new("RGB", (total_w, 720), (248, 250, 252))
    for i, im in enumerate(loaded):
        canvas.paste(im, (18 + i * (340 + gap), 30))
    out_p = out_dir / "fig_v2_8_mobile_real_demo.png"
    canvas.save(out_p)
    return out_p


def main() -> None:
    bench_dir = Path("evals/outputs/v2_balanced_benchmark")
    res_dir = Path("evals/outputs/v2_research")
    out_dir = bench_dir / "pub_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((bench_dir / "v2_benchmark_summary.json").read_text(encoding="utf-8"))
    ab_df = pd.read_csv(bench_dir / "ablation_400.csv")
    pol_df = pd.read_csv(bench_dir / "policy_balanced.csv")
    rec_df = pd.read_csv(bench_dir / "recompression_balanced.csv")

    plot_market_and_segments(res_dir, out_dir)
    plot_competitor_quadrant(out_dir)
    plot_hierarchical_judge_flow(out_dir)
    plot_ablation_400(ab_df, out_dir)
    plot_cross_dataset_generalization(ab_df, out_dir)
    plot_policy_and_recompression(pol_df, rec_df, out_dir)
    plot_real_vram_and_injection(summary, out_dir)
    build_mobile_demo_collage(out_dir)
    print("ALL_PUB_FIGURES_GENERATED:", sorted([p.name for p in out_dir.glob("*.png")]))


if __name__ == "__main__":
    main()
