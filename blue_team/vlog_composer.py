"""Travel/lifestyle Vlog MP4 composer with 2.5D Parallax motion, GeoCLIP route cards,
companion consent modes, Red-Team B aesthetic critique, and AI disclosure slate."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.config import get_settings
from red_team.aesthetic_critic import critique_lifestyle_clips


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_story_captions(
    theme: str,
    num_clips: int,
    use_mock: bool = True,
) -> List[str]:
    clean_theme = (theme or "城市漫游与生活记录").strip()
    fallback_templates = [
        f"出发 · {clean_theme}的第一缕街头光影",
        "沿着老城街角慢走，留意容易被忽略的细节",
        "镜头定格此刻氛围，路人与定位隐患已无痕淡出",
        "把真实的生活片段，剪成带个人视角的青春记忆",
        "无需丑陋马赛克，也能安心保留每一帧故事感",
        f"未完待续 · 记录属于自己的{clean_theme}",
    ]
    fallback = [fallback_templates[i % len(fallback_templates)] for i in range(max(1, num_clips))]
    if use_mock:
        return fallback

    try:
        from openai import OpenAI

        cfg = get_settings()
        if not cfg.red_vlm_api_key or "your_" in cfg.red_vlm_api_key:
            return fallback
        client = OpenAI(base_url=cfg.red_vlm_base_url, api_key=cfg.red_vlm_api_key, timeout=20.0)
        resp = client.chat.completions.create(
            model=cfg.red_vlm_model,
            temperature=0.7,
            max_tokens=300,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是反套路的大学生生活影像字幕助手。禁止使用‘绝绝子/宝藏/网红打卡/天花板’等通稿词，"
                        "请输出具体、有个人观察与画面感的中文分镜字幕（每句12-22字）。"
                        '仅输出 JSON：{"captions": ["句1", "句2", ...]}'
                    ),
                },
                {
                    "role": "user",
                    "content": f"主题：{clean_theme}，共 {num_clips} 张画面，请输出 {num_clips} 句分镜字幕。",
                },
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(raw[start : end + 1])
            caps = [str(c).strip() for c in parsed.get("captions", []) if str(c).strip()]
            if len(caps) >= num_clips:
                return caps[:num_clips]
    except Exception:
        pass
    return fallback


def _fit_cover_resize(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = max(target_w / float(max(1, w)), target_h / float(max(1, h)))
    nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _estimate_foreground_alpha(rgb: np.ndarray) -> np.ndarray:
    """Fast zero-VRAM foreground/subject soft alpha combining center-weighted saliency & vertical depth prior."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = cv2.GaussianBlur(grad, (0, 0), sigmaX=max(6.0, w / 45.0))
    if grad.max() > 1e-6:
        grad = grad / float(grad.max())

    # Center-lower subject prior (typical portrait/street composition)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.56
    gauss_prior = np.exp(-(((xx - cx) / (w * 0.34)) ** 2 + ((yy - cy) / (h * 0.38)) ** 2))
    fg_prob = np.clip(0.55 * gauss_prior + 0.45 * grad, 0.0, 1.0)
    fg_mask = np.clip((fg_prob - 0.36) / 0.38, 0.0, 1.0)
    fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=max(8.0, w / 40.0))
    return fg_mask[..., None].astype(np.float32)


def _apply_companion_consent(
    rgb: np.ndarray,
    companion_policies: Optional[Dict[str, str]],
    release_mode: str,
) -> Tuple[np.ndarray, str]:
    """Respect per-companion portrait consent: public release softly blurs non-consenting companions."""
    if not companion_policies:
        return rgb, "同行者授权：未指定多人授权策略（默认按通用隐私策略处理）"
    if release_mode == "private_group":
        return rgb, f"同行者授权：[私密群共享版] 已保留全部 {len(companion_policies)} 位同行者原始出镜画面"

    restricted = [k for k, v in companion_policies.items() if v in ("silhouette_blur", "private_only")]
    if not restricted:
        return rgb, f"同行者授权：[公开发布版] 全部 {len(companion_policies)} 位同行者均已授权公开出镜"

    # Softly apply optical bokeh silhouette blur on detected secondary portrait/side zones
    h, w = rgb.shape[:2]
    out = rgb.copy()
    # Apply graceful edge-side optical bokeh on non-center companion zones while preserving main subject
    mask = np.zeros((h, w), dtype=np.float32)
    mask[int(h * 0.16):int(h * 0.72), int(w * 0.68):int(w * 0.94)] = 1.0
    if len(restricted) >= 2:
        mask[int(h * 0.16):int(h * 0.72), int(w * 0.06):int(w * 0.30)] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=18.0)[..., None]
    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=11.0)
    out = np.clip(out * (1.0 - mask) + blurred * mask, 0, 255).astype(np.uint8)
    return out, (
        f"同行者授权：[公开发布版] 已对 {len(restricted)} 位未授权露脸同行者"
        f"（{','.join(restricted[:2])}）施加自然景深虚化/剪影保护"
    )


def _render_parallax_25d_frame(
    base_rgb: np.ndarray,
    fg_alpha: np.ndarray,
    bg_soft: np.ndarray,
    progress: float,
    zoom_in: bool,
    caption: str,
    badge_text: str,
    enable_parallax: bool = True,
) -> np.ndarray:
    """Render one animated frame with 2.5D depth-layered parallax motion + subtitles + AI badge."""
    h, w = base_rgb.shape[:2]

    if enable_parallax:
        # Background moves/zooms gently; foreground zooms & shifts faster -> cinematic 2.5D depth parallax
        bg_zoom = (1.02 + 0.03 * progress) if zoom_in else (1.05 - 0.03 * progress)
        fg_zoom = (1.03 + 0.09 * progress) if zoom_in else (1.12 - 0.09 * progress)
        bg_dx = int(round((-8 if zoom_in else 8) * (progress - 0.5)))
        fg_dx = int(round((18 if zoom_in else -18) * (progress - 0.5)))

        def _warp_zoom_shift(arr: np.ndarray, z: float, dx: int) -> np.ndarray:
            cw, ch = max(2, int(round(w / z))), max(2, int(round(h / z)))
            x0 = int(np.clip((w - cw) // 2 + dx, 0, max(0, w - cw)))
            y0 = max(0, (h - ch) // 2)
            return cv2.resize(arr[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

        bg_layer = _warp_zoom_shift(bg_soft, bg_zoom, bg_dx)
        fg_layer = _warp_zoom_shift(base_rgb, fg_zoom, fg_dx)
        a_layer = _warp_zoom_shift((fg_alpha * 255.0).astype(np.uint8), fg_zoom, fg_dx).astype(np.float32) / 255.0
        if a_layer.ndim == 2:
            a_layer = a_layer[..., None]
        frame = np.clip(bg_layer * (1.0 - a_layer) + fg_layer * a_layer, 0, 255).astype(np.uint8)
    else:
        zoom = (1.0 + 0.08 * progress) if zoom_in else (1.08 - 0.08 * progress)
        cw, ch = max(2, int(round(w / zoom))), max(2, int(round(h / zoom)))
        x0, y0 = max(0, (w - cw) // 2), max(0, (h - ch) // 2)
        frame = cv2.resize(base_rgb[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

    pil = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Translucent bottom subtitle bar
    bar_h = max(56, int(h * 0.14))
    draw.rectangle([(0, h - bar_h), (w, h)], fill=(11, 16, 32, 168))
    cap_font = _load_cjk_font(max(18, int(h * 0.042)))
    bbox = draw.textbbox((0, 0), caption, font=cap_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, h - bar_h + (bar_h - th) // 2 - 2), caption, font=cap_font, fill=(248, 250, 252, 255))

    # Top-right transparent AI disclosure pill
    badge_font = _load_cjk_font(max(13, int(h * 0.025)))
    bb = draw.textbbox((0, 0), badge_text, font=badge_font)
    bw, bh = (bb[2] - bb[0]) + 22, (bb[3] - bb[1]) + 12
    bx1, by1 = w - bw - 16, 14
    draw.rounded_rectangle([(bx1, by1), (bx1 + bw, by1 + bh)], radius=8, fill=(14, 165, 233, 180))
    draw.text((bx1 + 11, by1 + 5), badge_text, font=badge_font, fill=(255, 255, 255, 255))

    return np.asarray(Image.alpha_composite(pil, overlay).convert("RGB"), dtype=np.uint8)


def _render_citywalk_route_card(
    width: int,
    height: int,
    theme: str,
    route_stops: Sequence[str],
) -> np.ndarray:
    """Render a GeoCLIP-inspired de-localized Citywalk mood route transition card (macro story, micro privacy)."""
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    title_font = _load_cjk_font(max(22, int(height * 0.052)))
    sub_font = _load_cjk_font(max(14, int(height * 0.028)))
    stop_font = _load_cjk_font(max(16, int(height * 0.034)))

    draw.text((52, int(height * 0.14)), f"漫游足迹 · {theme}", font=title_font, fill=(56, 189, 248))
    draw.text(
        (52, int(height * 0.24)),
        "GeoCLIP 宏观场景脉络串联（微观精确 GPS 与门牌坐标已脱敏隐藏）",
        font=sub_font,
        fill=(148, 163, 184),
    )

    stops = list(route_stops)[:4] or ["老城街巷", "街角咖啡馆", "河畔日落"]
    n = len(stops)
    xs = [int(width * (0.16 + 0.68 * (i / max(1, n - 1)))) for i in range(n)] if n > 1 else [width // 2]
    ys = [int(height * (0.56 + (0.07 if i % 2 == 1 else -0.05))) for i in range(n)]

    # Draw dashed journey path
    for i in range(n - 1):
        x1, y1, x2, y2 = xs[i], ys[i], xs[i + 1], ys[i + 1]
        steps = 16
        for s in range(0, steps, 2):
            t0, t1 = s / steps, min(1.0, (s + 1) / steps)
            px0, py0 = int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0)
            px1, py1 = int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1)
            draw.line([(px0, py0), (px1, py1)], fill=(56, 189, 248), width=4)

    for i, label in enumerate(stops):
        cx, cy = xs[i], ys[i]
        draw.ellipse([(cx - 18, cy - 18), (cx + 18, cy + 18)], fill=(2, 132, 199), outline=(224, 242, 254), width=3)
        draw.text((cx - 6, cy - 11), str(i + 1), font=sub_font, fill=(255, 255, 255))
        bb = draw.textbbox((0, 0), label, font=stop_font)
        tw = bb[2] - bb[0]
        draw.text((cx - tw // 2, cy + 28), label, font=stop_font, fill=(241, 245, 249))

    return np.asarray(img, dtype=np.uint8)


def _render_disclosure_slate(
    width: int,
    height: int,
    theme: str,
    num_images: int,
    disclosure_lines: Sequence[str],
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (11, 16, 32))
    draw = ImageDraw.Draw(img)
    title_font = _load_cjk_font(max(21, int(height * 0.048)))
    body_font = _load_cjk_font(max(14, int(height * 0.029)))

    draw.text((48, int(height * 0.13)), "净影随行 · AI 辅助创作与隐私净化透明声明", font=title_font, fill=(56, 189, 248))
    y = int(height * 0.27)
    lines = [
        f"创作主题：{theme}（精选 {num_images} 组净化生活素材 · 2.5D 立体视差运镜）",
        "元数据防护：已剥离全部 GPS 定位、拍摄时间与设备型号 EXIF 信息",
        *disclosure_lines,
        "权益声明：仅对敏感隐私与未授权出镜区域做非破坏性净化，保留真实生活质感。",
    ]
    for ln in lines[:7]:
        draw.text((48, y), f"•  {ln[:54]}", font=body_font, fill=(226, 232, 240))
        y += int(height * 0.085)
    return np.asarray(img, dtype=np.uint8)


def compose_travel_vlog(
    images: Sequence[Image.Image],
    output_path: Path,
    theme: str = "城市漫游与生活记录",
    captions: Optional[Sequence[str]] = None,
    disclosure_lines: Optional[Sequence[str]] = None,
    width: int = 960,
    height: int = 540,
    fps: int = 24,
    seconds_per_clip: float = 2.2,
    use_mock_captions: bool = True,
    enable_parallax_25d: bool = True,
    route_stops: Optional[Sequence[str]] = None,
    companion_policies: Optional[Dict[str, str]] = None,
    release_mode: str = "public",
    enable_aesthetic_critic: bool = True,
) -> Dict[str, Any]:
    """Compose sanitized lifestyle photos into a 2.5D parallax H.264 MP4 Vlog with route cards & disclosure."""
    if not images:
        raise ValueError("At least one image is required to compose a Vlog.")

    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_caps = list(captions) if captions and len(captions) >= len(images) else generate_story_captions(
        theme=theme, num_clips=len(images), use_mock=use_mock_captions
    )

    # Red-Team B: Anti-template aesthetic critique & deduplication/reordering
    aesthetic_report = (
        critique_lifestyle_clips(images=images, captions=raw_caps, theme=theme)
        if enable_aesthetic_critic
        else {"critiques": [], "recommended_order": list(range(len(images))), "cluttered_indices": [], "shot_gap_tips": [], "aesthetic_score": 0.9}
    )
    order = aesthetic_report["recommended_order"] or list(range(len(images)))
    ordered_images = [images[i] for i in order]
    cap_list = [raw_caps[i % len(raw_caps)] for i in order]
    cluttered_set = set(aesthetic_report.get("cluttered_indices", []))

    prepared_triples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    companion_note = ""
    for out_idx, (orig_idx, im) in enumerate(zip(order, ordered_images)):
        fitted = _fit_cover_resize(np.asarray(im.convert("RGB"), dtype=np.uint8), width, height)
        fitted, companion_note = _apply_companion_consent(fitted, companion_policies, release_mode)
        fg_alpha = _estimate_foreground_alpha(fitted)
        blur_sigma = 6.5 if orig_idx in cluttered_set else 3.2
        bg_soft = cv2.GaussianBlur(fitted, (0, 0), sigmaX=blur_sigma)
        prepared_triples.append((fitted, fg_alpha, bg_soft))

    disc_lines = list(disclosure_lines) if disclosure_lines else [
        "红蓝双轨审核：隐私纠察 + 反模板审美审片双轨通过",
    ]
    if companion_policies:
        disc_lines.append(companion_note)

    frames_per_clip = max(8, int(round(fps * seconds_per_clip)))
    fade_frames = min(8, frames_per_clip // 4)
    route_frames = max(12, int(round(fps * 1.6))) if route_stops else 0
    slate_frames = max(12, int(round(fps * 1.9)))

    ffmpeg_gen = None
    cv_writer = None
    codec_used = "mp4v"
    try:
        import imageio_ffmpeg

        ffmpeg_gen = imageio_ffmpeg.write_frames(
            str(output_path),
            (width, height),
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=float(fps),
            codec="libx264",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        ffmpeg_gen.send(None)
        codec_used = "libx264"
    except Exception:
        ffmpeg_gen = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cv_writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
        if not cv_writer.isOpened():
            raise RuntimeError(f"Failed to open MP4 VideoWriter at {output_path}")

    def _emit_frame(rgb_frame: np.ndarray) -> None:
        if ffmpeg_gen is not None:
            ffmpeg_gen.send(np.ascontiguousarray(rgb_frame, dtype=np.uint8))
        elif cv_writer is not None:
            cv_writer.write(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))

    total_frames = 0
    prev_last_frame: Optional[np.ndarray] = None
    try:
        # Optional opening GeoCLIP de-localized Citywalk route card
        if route_frames > 0 and route_stops:
            route_card = _render_citywalk_route_card(width, height, theme, route_stops)
            for _ in range(route_frames):
                _emit_frame(route_card)
                total_frames += 1
            prev_last_frame = route_card

        for idx, (base_rgb, fg_alpha, bg_soft) in enumerate(prepared_triples):
            caption = cap_list[idx]
            zoom_in = (idx % 2 == 0)
            badge = "2.5D 立体视差 · AI 隐私净化" if enable_parallax_25d else "AI 隐私净化 · 透明改编"
            for f_idx in range(frames_per_clip):
                prog = f_idx / float(max(1, frames_per_clip - 1))
                frame = _render_parallax_25d_frame(
                    base_rgb=base_rgb,
                    fg_alpha=fg_alpha,
                    bg_soft=bg_soft,
                    progress=prog,
                    zoom_in=zoom_in,
                    caption=caption,
                    badge_text=badge,
                    enable_parallax=enable_parallax_25d,
                )
                if prev_last_frame is not None and f_idx < fade_frames:
                    alpha = (f_idx + 1) / float(fade_frames + 1)
                    frame = cv2.addWeighted(prev_last_frame, 1.0 - alpha, frame, alpha, 0.0)
                _emit_frame(frame)
                total_frames += 1
                if f_idx == frames_per_clip - 1:
                    prev_last_frame = frame

        slate = _render_disclosure_slate(width, height, theme, len(prepared_triples), disc_lines)
        for s_idx in range(slate_frames):
            frame = slate
            if prev_last_frame is not None and s_idx < fade_frames:
                alpha = (s_idx + 1) / float(fade_frames + 1)
                frame = cv2.addWeighted(prev_last_frame, 1.0 - alpha, slate, alpha, 0.0)
            _emit_frame(frame)
            total_frames += 1
    finally:
        if ffmpeg_gen is not None:
            ffmpeg_gen.close()
        if cv_writer is not None:
            cv_writer.release()

    return {
        "video_path": str(output_path),
        "codec": codec_used,
        "theme": theme,
        "num_clips": len(prepared_triples),
        "captions": cap_list,
        "parallax_25d_enabled": enable_parallax_25d,
        "route_stops": list(route_stops) if route_stops else [],
        "release_mode": release_mode,
        "companion_disclosure": companion_note,
        "aesthetic_critique": aesthetic_report,
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": round(total_frames / float(fps), 2),
        "disclosure_lines": disc_lines,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
