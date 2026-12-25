import math
from typing import Any

import cv2
import numpy as np

from .time_velocity import ease_out_expo

CAMERA_MOTION_FX = [
    "ease_out_zoom_pulse",
    "bass_directional_shake",
    "handheld_float",
    "pendulum_tilt_swing",
    "whip_pan_swipe",
    "micro_spin_snap",
    "fisheye_lens_pulse",
    "dolly_vertigo_zoom",
    "auto_center_track_9x16",
    "perspective_3d_tilt",
]


def crop_and_track_9x16(
    frame: np.ndarray,
    cx_norm: float,
    cy_norm: float,
    out_w: int = 1080,
    out_h: int = 1920,
    zoom: float = 1.0,
) -> np.ndarray:
    """Crop/resize frame cleanly to 9:16 keeping dancer centered and trimming outer Chinese margins."""
    h, w = frame.shape[:2]
    # Enforce >= 1.05 inner crop to eliminate edge watermarks/UI overlays
    z = max(1.05, float(zoom))
    target_ar = out_w / float(out_h)

    if w / float(h) >= target_ar:
        crop_h = h / z
        crop_w = crop_h * target_ar
    else:
        crop_w = w / z
        crop_h = crop_w / target_ar

    cx = cx_norm * w
    cy = cy_norm * h
    x0 = max(0.0, min(w - crop_w, cx - crop_w / 2.0))
    y0 = max(0.0, min(h - crop_h, cy - crop_h / 2.0))

    x1 = int(round(x0))
    y1 = int(round(y0))
    x2 = min(w, max(x1 + 2, int(round(x0 + crop_w))))
    y2 = min(h, max(y1 + 2, int(round(y0 + crop_h))))
    roi = frame[y1:y2, x1:x2]
    return cv2.resize(roi, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def apply_camera_motion(
    frame: np.ndarray,
    t: float,
    beat_phase: float,
    drop_pulse: float,
    active_fx: list[dict[str, Any]],
    cx_norm: float,
    cy_norm: float,
    out_w: int = 1080,
    out_h: int = 1920,
) -> np.ndarray:
    """Apply smooth 9:16 dancer tracking + active CapCut-style camera/lens motion FX."""
    zoom = 1.05
    tx, ty = 0.0, 0.0
    angle = 0.0
    fx_names = {ev["fx"]: ev for ev in active_fx}

    if "auto_center_track_9x16" in fx_names:
        zoom = max(zoom, 1.07)

    if "ease_out_zoom_pulse" in fx_names:
        inten = float(fx_names["ease_out_zoom_pulse"].get("intensity", 1.0))
        pulse = (1.0 - ease_out_expo(beat_phase)) * 0.11 * inten
        zoom += pulse

    if "dolly_vertigo_zoom" in fx_names:
        ev = fx_names["dolly_vertigo_zoom"]
        u = (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])
        zoom += 0.14 * math.sin(math.pi * max(0.0, min(1.0, u)))

    if "handheld_float" in fx_names:
        tx += math.sin(t * 2.1) * 10.0 + math.cos(t * 1.3) * 6.0
        ty += math.cos(t * 1.8) * 12.0
        angle += math.sin(t * 1.4) * 0.7
        zoom = max(zoom, 1.08)

    if "pendulum_tilt_swing" in fx_names:
        inten = float(fx_names["pendulum_tilt_swing"].get("intensity", 1.0))
        angle += math.sin(t * 3.14159) * 3.8 * inten
        zoom = max(zoom, 1.11)

    if "bass_directional_shake" in fx_names and drop_pulse > 0.02:
        inten = float(fx_names["bass_directional_shake"].get("intensity", 1.0))
        amp = drop_pulse * 22.0 * inten
        tx += math.sin(t * 58.0) * amp
        ty += math.cos(t * 47.0) * amp * 0.85
        zoom = max(zoom, 1.10)

    if "whip_pan_swipe" in fx_names:
        ev = fx_names["whip_pan_swipe"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        tx += math.sin(u * math.pi) * (out_w * 0.14)
        zoom = max(zoom, 1.12)

    if "micro_spin_snap" in fx_names:
        ev = fx_names["micro_spin_snap"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        angle += (1.0 - ease_out_expo(u)) * 11.0 * (1 if int(ev["start"]) % 2 == 0 else -1)
        zoom = max(zoom, 1.14)

    img = crop_and_track_9x16(frame, cx_norm, cy_norm, out_w=out_w, out_h=out_h, zoom=zoom)

    if abs(angle) > 0.05 or abs(tx) > 0.5 or abs(ty) > 0.5:
        m = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), angle, 1.0)
        m[0, 2] += tx
        m[1, 2] += ty
        img = cv2.warpAffine(img, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    if "perspective_3d_tilt" in fx_names:
        ev = fx_names["perspective_3d_tilt"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        shift = out_w * 0.045 * math.sin(u * math.pi)
        src_pts = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
        dst_pts = np.float32([[shift, 0], [out_w - shift, 0], [out_w, out_h], [0, out_h]])
        pm = cv2.getPerspectiveTransform(src_pts, dst_pts)
        img = cv2.warpPerspective(img, pm, (out_w, out_h), borderMode=cv2.BORDER_REFLECT_101)

    if "fisheye_lens_pulse" in fx_names and drop_pulse > 0.05:
        k = -0.18 * drop_pulse
        h, w = img.shape[:2]
        map_x, map_y = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
        r2 = map_x * map_x + map_y * map_y
        factor = 1.0 + k * r2
        ux = ((map_x * factor + 1.0) * 0.5 * (w - 1)).astype(np.float32)
        uy = ((map_y * factor + 1.0) * 0.5 * (h - 1)).astype(np.float32)
        img = cv2.remap(img, ux, uy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    return img
