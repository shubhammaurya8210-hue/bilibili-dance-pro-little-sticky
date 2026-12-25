import bisect
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .dance_analyzer import DancerMaskExtractor
from .fx_plugins.ai_body_mask import AI_BODY_MASK_FX, BodyMaskEffectsState
from .fx_plugins.camera_motion import apply_camera_motion
from .fx_plugins.glitch_cyber import apply_glitch_cyber
from .fx_plugins.light_color_luts import apply_light_color_fx
from .fx_plugins.time_velocity import build_time_remap_indices
from .fx_plugins.transitions_framing import apply_transitions_framing


def _interp_center(t: float, sample_times: list[float], cx_list: list[float], cy_list: list[float]) -> tuple[float, float]:
    if not sample_times:
        return 0.5, 0.48
    idx = bisect.bisect_left(sample_times, t)
    if idx <= 0:
        return cx_list[0], cy_list[0]
    if idx >= len(sample_times):
        return cx_list[-1], cy_list[-1]
    t0, t1 = sample_times[idx - 1], sample_times[idx]
    alpha = (t - t0) / max(1e-6, t1 - t0)
    cx = cx_list[idx - 1] * (1.0 - alpha) + cx_list[idx] * alpha
    cy = cy_list[idx - 1] * (1.0 - alpha) + cy_list[idx] * alpha
    return cx, cy


def _beat_and_drop_pulse(t: float, beats: list[float], drops: list[float]) -> tuple[float, float]:
    beat_phase = 1.0
    if beats:
        idx = bisect.bisect_right(beats, t) - 1
        if idx >= 0:
            next_b = beats[idx + 1] if idx + 1 < len(beats) else beats[idx] + 0.5
            beat_phase = max(0.0, min(1.0, (t - beats[idx]) / max(0.15, next_b - beats[idx])))

    drop_pulse = 0.0
    if drops:
        idx = bisect.bisect_right(drops, t) - 1
        if idx >= 0:
            dt = t - drops[idx]
            if 0.0 <= dt <= 0.45:
                drop_pulse = math.exp(-dt * 7.0)
    return beat_phase, drop_pulse


def render_edited_video(
    raw_video: Path,
    out_silent_mp4: Path,
    dance_info: dict[str, Any],
    match_info: dict[str, Any],
    edit_script: dict[str, Any],
    target_fps: float = 60.0,
    out_w: int = 1080,
    out_h: int = 1920,
) -> Path:
    """Render full 1080x1920 60fps beat-synced timeline across all 6 modular FX plugins."""
    cap = cv2.VideoCapture(str(raw_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open raw video: {raw_video}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or dance_info.get("src_fps") or 30.0)
    raw_frames: list[np.ndarray] = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        raw_frames.append(frm)
    cap.release()

    if not raw_frames:
        raise RuntimeError("No frames decoded from raw video")

    events = edit_script.get("events") or []
    beats = match_info.get("beat_times") or []
    drops = match_info.get("heavy_drop_times") or [2.0]
    first_drop = float(drops[0]) if drops else 2.0
    total_dur = float(match_info["target_duration"])
    lut_name = str(edit_script.get("lut") or "dark_phonk_moody")
    hook_caption = str(edit_script.get("hook_caption") or "")

    remap_idx, time_meta = build_time_remap_indices(
        src_frames=len(raw_frames),
        src_fps=src_fps,
        target_fps=target_fps,
        target_duration=total_dur,
        timeline_events=events,
        beat_times=beats,
        drop_times=drops,
        base_tempo_ratio=float(match_info.get("tempo_ratio") or 1.0),
    )

    ai_mask_set = set(AI_BODY_MASK_FX)
    needs_mask_ever = any(ev.get("fx") in ai_mask_set for ev in events)
    mask_extractor = DancerMaskExtractor(use_rembg_fallback=True) if needs_mask_ever else None
    mask_state = BodyMaskEffectsState()

    sample_times = dance_info.get("sample_times") or []
    cx_list = dance_info.get("center_x") or []
    cy_list = dance_info.get("center_y") or []

    # Stream rendered 1080x1920 frames directly into FFmpeg pipe (zero raw frame disk bloat!)
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{target_fps}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(out_silent_mp4),
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Reuse last computed mask on adjacent 60fps interpolated frames when source frame index didn't advance
    cached_src_idx = -1
    cached_mask: np.ndarray | None = None

    try:
        for out_i, src_i in enumerate(remap_idx):
            t = out_i / float(target_fps)
            active_fx = [ev for ev in events if ev["start"] <= t <= ev["end"]]
            beat_phase, drop_pulse = _beat_and_drop_pulse(t, beats, drops)
            src_t = (src_i / src_fps)
            cx_norm, cy_norm = _interp_center(src_t, sample_times, cx_list, cy_list)

            frame = apply_camera_motion(
                raw_frames[int(src_i)],
                t=t,
                beat_phase=beat_phase,
                drop_pulse=drop_pulse,
                active_fx=active_fx,
                cx_norm=cx_norm,
                cy_norm=cy_norm,
                out_w=out_w,
                out_h=out_h,
            )

            active_mask_fx = [ev for ev in active_fx if ev["fx"] in ai_mask_set]
            if active_mask_fx and mask_extractor is not None:
                if int(src_i) != cached_src_idx or cached_mask is None:
                    cached_mask = mask_extractor.get_mask(frame)
                    cached_src_idx = int(src_i)
                frame = mask_state.apply(frame, cached_mask, t=t, drop_pulse=drop_pulse, active_fx=active_mask_fx)

            frame = apply_glitch_cyber(frame, t=t, drop_pulse=drop_pulse, active_fx=active_fx)
            frame = apply_light_color_fx(frame, t=t, drop_pulse=drop_pulse, lut_name=lut_name, active_fx=active_fx)
            frame = apply_transitions_framing(
                frame, t=t, total_dur=total_dur, first_drop_t=first_drop, active_fx=active_fx, hook_caption=hook_caption
            )

            if ff_proc.stdin:
                ff_proc.stdin.write(frame.tobytes())
    finally:
        if mask_extractor is not None:
            mask_extractor.close()
        if ff_proc.stdin and not ff_proc.stdin.closed:
            ff_proc.stdin.close()

    stderr_bytes = ff_proc.stderr.read() if ff_proc.stderr else b""
    if ff_proc.stderr and not ff_proc.stderr.closed:
        ff_proc.stderr.close()
    ff_proc.wait(timeout=600)
    if ff_proc.returncode != 0 or not out_silent_mp4.exists() or out_silent_mp4.stat().st_size < 50_000:
        raise RuntimeError(f"FFmpeg video encode failed: {(stderr_bytes or b'').decode('utf-8', 'ignore')[-300:]}")

    print(f"[fx_engine] Rendered {len(remap_idx)} frames @ {target_fps}fps -> {out_silent_mp4.name} ({time_meta})")
    return out_silent_mp4
