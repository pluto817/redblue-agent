"""Travel/lifestyle Vlog MP4 composer with Ken Burns motion, captions, and AI disclosure slate."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.config import get_settings


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a CJK-capable system font with graceful fallback."""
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
    """Generate personalized travel/lifestyle subtitles for each photo clip."""
    clean_theme = (theme or "城市漫游与生活记录").strip()
    fallback_templates = [
        f"开启今日记录：{clean_theme}",
        "捕捉街头光影与不期而遇的小确幸",
        "镜头定格此刻氛围，隐私已由 AI 无痕守护",
        "把平凡日常剪成有温度的青春高光",
        "每一帧都保留真实质感，安心分享每一刻",
        f"未完待续 · {clean_theme}",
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
                        "你是大学生生活影像短片文案助手。根据用户主题，为一组旅行/探店/校园照片"
                        "生成简洁、有个人视角与画面感的中文分镜字幕（每句12-22字）。"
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
    """Center-crop and resize an RGB image to fill (target_w, target_h) without distortion."""
    h, w = rgb.shape[:2]
    scale = max(target_w / float(max(1, w)), target_h / float(max(1, h)))
    nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _render_ken_burns_frame(
    base_rgb: np.ndarray,
    progress: float,
    zoom_in: bool,
    caption: str,
    badge_text: str,
) -> np.ndarray:
    """Render one animated frame with smooth zoom/pan, bottom caption bar, and top-right AI badge."""
    h, w = base_rgb.shape[:2]
    zoom = (1.0 + 0.08 * progress) if zoom_in else (1.08 - 0.08 * progress)
    crop_w = max(2, int(round(w / zoom)))
    crop_h = max(2, int(round(h / zoom)))
    x0 = max(0, (w - crop_w) // 2)
    y0 = max(0, (h - crop_h) // 2)
    cropped = base_rgb[y0 : y0 + crop_h, x0 : x0 + crop_w]
    frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    pil = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Translucent bottom subtitle bar
    bar_h = max(56, int(h * 0.14))
    draw.rectangle([(0, h - bar_h), (w, h)], fill=(11, 16, 32, 165))
    cap_font = _load_cjk_font(max(18, int(h * 0.042)))
    bbox = draw.textbbox((0, 0), caption, font=cap_font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, h - bar_h + (bar_h - th) // 2 - 2), caption, font=cap_font, fill=(248, 250, 252, 255))

    # Top-right transparent AI privacy disclosure pill
    badge_font = _load_cjk_font(max(13, int(h * 0.025)))
    bb = draw.textbbox((0, 0), badge_text, font=badge_font)
    bw = (bb[2] - bb[0]) + 22
    bh = (bb[3] - bb[1]) + 12
    bx1, by1 = w - bw - 16, 14
    draw.rounded_rectangle([(bx1, by1), (bx1 + bw, by1 + bh)], radius=8, fill=(14, 165, 233, 175))
    draw.text((bx1 + 11, by1 + 5), badge_text, font=badge_font, fill=(255, 255, 255, 255))

    composed = Image.alpha_composite(pil, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def _render_disclosure_slate(
    width: int,
    height: int,
    theme: str,
    num_images: int,
    disclosure_lines: Sequence[str],
) -> np.ndarray:
    """Render an end-card transparently disclosing AI edits and privacy sanitization."""
    img = Image.new("RGB", (width, height), (11, 16, 32))
    draw = ImageDraw.Draw(img)
    title_font = _load_cjk_font(max(22, int(height * 0.052)))
    body_font = _load_cjk_font(max(15, int(height * 0.032)))

    draw.text((48, int(height * 0.16)), "净影随行 · AI 辅助创作与隐私净化透明声明", font=title_font, fill=(56, 189, 248))
    y = int(height * 0.32)
    lines = [
        f"创作主题：{theme}（共 {num_images} 组净化生活素材）",
        "元数据防护：已剥离全部 GPS 定位、拍摄时间与设备型号 EXIF 信息",
        *disclosure_lines,
        "权益声明：本短片仅对敏感隐私区域执行非破坏性局部净化，保留真实生活画面。",
    ]
    for ln in lines[:6]:
        draw.text((48, y), f"•  {ln}", font=body_font, fill=(226, 232, 240))
        y += int(height * 0.09)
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
) -> Dict[str, Any]:
    """Compose sanitized lifestyle photos into a smooth MP4 Vlog with captions and AI disclosure slate."""
    if not images:
        raise ValueError("At least one image is required to compose a Vlog.")

    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap_list = list(captions) if captions and len(captions) >= len(images) else generate_story_captions(
        theme=theme, num_clips=len(images), use_mock=use_mock_captions
    )
    disc_lines = list(disclosure_lines) if disclosure_lines else [
        "隐私净化：采用红蓝对抗无痕消除与光学景深虚化，通过三层分层裁判校验",
    ]

    prepared = [_fit_cover_resize(np.asarray(im.convert("RGB"), dtype=np.uint8), width, height) for im in images]
    frames_per_clip = max(8, int(round(fps * seconds_per_clip)))
    fade_frames = min(8, frames_per_clip // 4)
    slate_frames = max(12, int(round(fps * 1.8)))

    # Prefer universal H.264 (yuv420p + faststart) via imageio-ffmpeg so Windows/mobile/browsers play natively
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
        for idx, base_rgb in enumerate(prepared):
            caption = cap_list[idx]
            zoom_in = (idx % 2 == 0)
            for f_idx in range(frames_per_clip):
                prog = f_idx / float(max(1, frames_per_clip - 1))
                frame = _render_ken_burns_frame(
                    base_rgb=base_rgb,
                    progress=prog,
                    zoom_in=zoom_in,
                    caption=caption,
                    badge_text="AI 隐私净化 · 透明改编",
                )
                if prev_last_frame is not None and f_idx < fade_frames:
                    alpha = (f_idx + 1) / float(fade_frames + 1)
                    frame = cv2.addWeighted(prev_last_frame, 1.0 - alpha, frame, alpha, 0.0)
                _emit_frame(frame)
                total_frames += 1
                if f_idx == frames_per_clip - 1:
                    prev_last_frame = frame

        slate = _render_disclosure_slate(width, height, theme, len(images), disc_lines)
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

    duration_sec = round(total_frames / float(fps), 2)
    return {
        "video_path": str(output_path),
        "codec": codec_used,
        "theme": theme,
        "num_clips": len(images),
        "captions": cap_list[: len(images)],
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "disclosure_lines": disc_lines,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
