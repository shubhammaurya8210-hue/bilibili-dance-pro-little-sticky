import math
from typing import Any

import cv2
import numpy as np

from .time_velocity import ease_out_expo

TRANSITIONS_FRAMING_FX = [
    "zoom_through_cut",
    "radial_spin_blur",
    "directional_motion_blur",
    "luma_fade",
    "flash_white_black_cut",
    "cinema_letterbox_open",
    "clean_split_accent",
    "kinetic_hook_text",
]


def apply_transitions_framing(
    frame: np.ndarray,
    t: float,
    total_dur: float,
    first_drop_t: float,
    active_fx: list[dict[str, Any]],
    hook_caption: str = "",
) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    fx_names = {ev["fx"]: ev for ev in active_fx}

    if "zoom_through_cut" in fx_names:
        ev = fx_names["zoom_through_cut"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        z = 1.0 + 0.35 * (1.0 - ease_out_expo(u))
        nh, nw = int(h * z), int(w * z)
        big = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LINEAR)
        y0, x0 = (nh - h) // 2, (nw - w) // 2
        out = big[y0 : y0 + h, x0 : x0 + w]

    if "radial_spin_blur" in fx_names:
        ev = fx_names["radial_spin_blur"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        ang = math.sin(u * math.pi) * 6.0
        if abs(ang) > 0.2:
            m1 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
            m2 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -ang, 1.0)
            r1 = cv2.warpAffine(out, m1, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            r2 = cv2.warpAffine(out, m2, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            out = cv2.addWeighted(out, 0.5, cv2.addWeighted(r1, 0.5, r2, 0.5, 0), 0.5, 0)

    if "directional_motion_blur" in fx_names:
        kernel = np.zeros((1, 15), dtype=np.float32)
        kernel[0, :] = 1.0 / 15.0
        out = cv2.filter2D(out, -1, kernel)

    if "luma_fade" in fx_names:
        if t < 0.45:
            out = (out.astype(np.float32) * (t / 0.45)).astype(np.uint8)
        elif t > total_dur - 0.45:
            out = (out.astype(np.float32) * max(0.0, (total_dur - t) / 0.45)).astype(np.uint8)

    if "flash_white_black_cut" in fx_names:
        ev = fx_names["flash_white_black_cut"]
        dt = abs(t - ev["start"])
        if dt < 0.14:
            alpha = 1.0 - (dt / 0.14)
            out = np.clip(out.astype(np.float32) + 190.0 * alpha, 0, 255).astype(np.uint8)

    if "clean_split_accent" in fx_names:
        ev = fx_names["clean_split_accent"]
        u = max(0.0, min(1.0, (t - ev["start"]) / max(0.1, ev["end"] - ev["start"])))
        bar = int(h * 0.08 * math.sin(u * math.pi))
        if bar > 2:
            out[:bar, : w // 2] = out[h - bar :, : w // 2]

    if "cinema_letterbox_open" in fx_names:
        if t < first_drop_t:
            bar_h = int(h * 0.085)
        elif t < first_drop_t + 0.45:
            u = ease_out_expo((t - first_drop_t) / 0.45)
            bar_h = int(h * 0.085 * (1.0 - u))
        else:
            bar_h = 0
        if bar_h > 0:
            out[:bar_h, :] = 0
            out[h - bar_h :, :] = 0

    if "kinetic_hook_text" in fx_names and hook_caption and 0.15 <= t <= 2.65:
        u = min(1.0, (t - 0.15) / 0.35)
        alpha = ease_out_expo(u) * (1.0 if t < 2.25 else max(0.0, (2.65 - t) / 0.40))
        if alpha > 0.05:
            overlay = out.copy()
            font = cv2.FONT_HERSHEY_DUPLEX
            txt = hook_caption[:38].strip()
            (tw, th), _ = cv2.getTextSize(txt, font, 1.15, 2)
            x = max(40, (w - tw) // 2)
            y = int(h * 0.14)
            cv2.putText(overlay, txt, (x + 2, y + 3), font, 1.15, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(overlay, txt, (x, y), font, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
            out = cv2.addWeighted(out, 1.0 - 0.9 * alpha, overlay, 0.9 * alpha, 0)

    return out
