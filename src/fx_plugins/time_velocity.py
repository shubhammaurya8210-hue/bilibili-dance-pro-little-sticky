import math
from typing import Any

import numpy as np


def ease_out_expo(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 1.0 if u >= 1.0 else 1.0 - math.pow(2.0, -10.0 * u)


def ease_in_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 4.0 * u * u * u if u < 0.5 else 1.0 - math.pow(-2.0 * u + 2.0, 3.0) / 2.0


def build_time_remap_indices(
    src_frames: int,
    src_fps: float,
    target_fps: float,
    target_duration: float,
    timeline_events: list[dict[str, Any]],
    beat_times: list[float],
    drop_times: list[float],
    base_tempo_ratio: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build smooth frame-index remap for all 8 Time & Velocity FX with beat-locked velocity curves."""
    n_out = max(1, int(round(target_duration * target_fps)))
    active_names = {ev.get("fx") for ev in timeline_events if ev.get("fx")}

    # Base continuous timeline speed envelope
    out_times = np.arange(n_out, dtype=np.float64) / float(target_fps)
    speed = np.full(n_out, max(0.92, min(1.08, base_tempo_ratio)), dtype=np.float64)
    freeze_mask = np.zeros(n_out, dtype=bool)
    reverse_src_override: dict[int, float] = {}

    for ev in timeline_events:
        fx = ev.get("fx", "")
        s_t = float(ev.get("start", 0.0))
        e_t = max(s_t + 0.15, float(ev.get("end", s_t + 1.0)))
        intensity = max(0.2, min(1.5, float(ev.get("intensity", 1.0))))
        i0 = max(0, int(s_t * target_fps))
        i1 = min(n_out, int(e_t * target_fps))
        if i1 <= i0:
            continue
        span = np.linspace(0.0, 1.0, i1 - i0)

        if fx == "velocity_ramp":
            # 0.75x slow-mo pre-beat -> 1.38x snap on drop -> smooth return
            curve = np.where(span < 0.45, 0.75 + 0.1 * span, 1.35 - 0.35 * ((span - 0.45) / 0.55))
            speed[i0:i1] *= curve
        elif fx == "ramp_in_intro":
            curve = 0.78 + 0.32 * np.array([ease_out_expo(u) for u in span])
            speed[i0:i1] *= curve
        elif fx == "dramatic_slowmo_bridge":
            curve = 1.0 - 0.28 * intensity * np.sin(np.pi * span)
            speed[i0:i1] *= np.clip(curve, 0.65, 1.05)
        elif fx == "flash_speed_burst":
            curve = 1.0 + 0.42 * intensity * np.exp(-((span - 0.25) ** 2) / 0.04)
            speed[i0:i1] *= curve
        elif fx == "beat_freeze_frame":
            # Freeze exact beat impact frame for ~0.12s
            f_len = min(i1 - i0, max(3, int(round(0.12 * target_fps))))
            freeze_mask[i0 : i0 + f_len] = True
        elif fx == "snare_stutter":
            # 2-step micro rhythmic stutter repeat at segment start
            step = max(2, int(round(0.08 * target_fps)))
            for k in range(i0, min(i1, i0 + step * 4)):
                if ((k - i0) // step) % 2 == 1:
                    reverse_src_override[k] = max(0.0, out_times[k - step])
        elif fx == "reverse_bounce_micro":
            # Subtle 0.22s ping-pong bounce on beat
            mid = i0 + (i1 - i0) // 2
            for k in range(i0, i1):
                if k >= mid:
                    mirror = max(0, mid - (k - mid))
                    reverse_src_override[k] = out_times[mirror]

    # Integrate speed curve cleanly and normalize so final frame lands right at source end
    dt = 1.0 / float(target_fps)
    effective_speed = np.where(freeze_mask, 0.0, speed)
    src_times = np.cumsum(effective_speed) * dt
    if src_times[-1] > 0:
        src_times *= ((src_frames - 1) / float(src_fps)) / src_times[-1]

    for k, override_t in reverse_src_override.items():
        src_times[k] = min(src_times[k], override_t * base_tempo_ratio)

    idx = np.clip(np.round(src_times * src_fps).astype(np.int32), 0, max(0, src_frames - 1))
    meta = {
        "smooth_60fps_flow": ("smooth_60fps_flow" in active_names) or (target_fps >= 59.0),
        "freeze_frames": int(np.sum(freeze_mask)),
        "time_fx_used": sorted(active_names & set(TIME_VELOCITY_FX)),
    }
    return idx, meta


TIME_VELOCITY_FX = [
    "velocity_ramp",
    "beat_freeze_frame",
    "snare_stutter",
    "reverse_bounce_micro",
    "smooth_60fps_flow",
    "flash_speed_burst",
    "ramp_in_intro",
    "dramatic_slowmo_bridge",
]
