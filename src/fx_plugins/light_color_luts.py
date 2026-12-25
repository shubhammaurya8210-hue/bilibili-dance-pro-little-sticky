import math
from typing import Any

import cv2
import numpy as np

LIGHT_COLOR_FX = [
    "halation_bloom_glow",
    "exposure_beat_flash",
    "anamorphic_lens_flare",
    "warm_light_leak",
    "film_burn_transition",
    "vignette_pulse",
    "film_grain_35mm",
    "crisp_unsharp_hd",
    "contrast_pop_drop",
    "color_strobe_tint",
]

# 12+ Procedural 3D Color LUT Presets: (bgr_gain, contrast, saturation, shadow_tint_bgr, highlight_tint_bgr)
COLOR_LUTS: dict[str, dict[str, Any]] = {
    "dark_phonk_moody": {"gain": [1.05, 0.96, 1.04], "contrast": 1.18, "sat": 0.85, "shadow": [18, 6, 14], "hi": [-4, -4, 8]},
    "teal_orange_cinema": {"gain": [1.06, 1.00, 1.05], "contrast": 1.12, "sat": 1.12, "shadow": [22, 12, -10], "hi": [-10, 6, 20]},
    "cyber_neon_magenta": {"gain": [1.14, 0.94, 1.15], "contrast": 1.16, "sat": 1.24, "shadow": [24, -4, 22], "hi": [14, -4, 18]},
    "gothic_noir_red": {"gain": [0.94, 0.92, 1.18], "contrast": 1.22, "sat": 0.82, "shadow": [4, 2, 18], "hi": [-6, -6, 22]},
    "luxury_warm_gold": {"gain": [0.94, 1.02, 1.12], "contrast": 1.09, "sat": 1.10, "shadow": [6, 10, 16], "hi": [-8, 12, 22]},
    "y2k_cool_chrome": {"gain": [1.14, 1.04, 0.96], "contrast": 1.14, "sat": 0.95, "shadow": [18, 12, 4], "hi": [16, 12, 8]},
    "pastel_dream_film": {"gain": [1.04, 1.02, 1.05], "contrast": 0.97, "sat": 1.06, "shadow": [16, 12, 18], "hi": [8, 10, 14]},
    "vibrant_usa_pop": {"gain": [1.03, 1.03, 1.06], "contrast": 1.10, "sat": 1.22, "shadow": [4, 4, 4], "hi": [6, 6, 8]},
    "midnight_blue_velvet": {"gain": [1.18, 1.00, 0.92], "contrast": 1.15, "sat": 0.92, "shadow": [28, 10, 2], "hi": [10, 4, -4]},
    "high_contrast_street": {"gain": [1.00, 1.00, 1.00], "contrast": 1.24, "sat": 0.90, "shadow": [-6, -6, -6], "hi": [10, 10, 10]},
    "vintage_kodak_2383": {"gain": [0.96, 1.03, 1.08], "contrast": 1.13, "sat": 1.05, "shadow": [14, 16, 6], "hi": [-4, 8, 16]},
    "emerald_shadow_editorial": {"gain": [1.02, 1.10, 0.96], "contrast": 1.14, "sat": 0.98, "shadow": [10, 20, 4], "hi": [2, 8, 8]},
}


def apply_color_lut(frame: np.ndarray, lut_name: str) -> np.ndarray:
    cfg = COLOR_LUTS.get(lut_name, COLOR_LUTS["dark_phonk_moody"])
    img = frame.astype(np.float32) / 255.0

    # Saturation adjustment via HSV
    if abs(cfg["sat"] - 1.0) > 0.01:
        hsv = cv2.cvtColor((img * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * cfg["sat"], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

    # S-curve style contrast + gain
    img = np.clip((img - 0.5) * cfg["contrast"] + 0.5, 0.0, 1.0)
    gain = np.array(cfg["gain"], dtype=np.float32)[None, None, :]
    img = np.clip(img * gain, 0.0, 1.0)

    # Split-tone shadow & highlight tints
    lum = (0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2])[:, :, None]
    sh = np.array(cfg["shadow"], dtype=np.float32)[None, None, :] / 255.0
    hi = np.array(cfg["hi"], dtype=np.float32)[None, None, :] / 255.0
    img = np.clip(img + (1.0 - lum) ** 1.5 * sh + (lum ** 1.5) * hi, 0.0, 1.0)
    return (img * 255.0).astype(np.uint8)


def apply_light_color_fx(
    frame: np.ndarray,
    t: float,
    drop_pulse: float,
    lut_name: str,
    active_fx: list[dict[str, Any]],
) -> np.ndarray:
    h, w = frame.shape[:2]
    out = apply_color_lut(frame, lut_name)
    fx_names = {ev["fx"]: ev for ev in active_fx}

    if "halation_bloom_glow" in fx_names:
        bright = np.clip(out.astype(np.float32) - 180.0, 0, 75.0)
        bloom = cv2.GaussianBlur(bright, (31, 31), 0)
        out = np.clip(out.astype(np.float32) + bloom * (0.9 + 0.6 * drop_pulse), 0, 255).astype(np.uint8)

    if "exposure_beat_flash" in fx_names and drop_pulse > 0.05:
        out = np.clip(out.astype(np.float32) + drop_pulse * 48.0, 0, 255).astype(np.uint8)

    if "anamorphic_lens_flare" in fx_names and drop_pulse > 0.15:
        streak = np.zeros((h, w, 3), dtype=np.float32)
        cy = int(h * 0.28)
        streak[cy - 4 : cy + 4, :] = np.array([255.0, 180.0, 110.0], dtype=np.float32) * drop_pulse * 0.45
        streak = cv2.GaussianBlur(streak, (101, 15), 0)
        out = np.clip(out.astype(np.float32) + streak, 0, 255).astype(np.uint8)

    if "warm_light_leak" in fx_names or "film_burn_transition" in fx_names:
        u = (t * 0.7) % 1.0
        leak = np.zeros((h, w, 3), dtype=np.float32)
        cx = int(w * (0.15 + 0.7 * abs(math.sin(u * math.pi))))
        cv2.circle(leak, (cx, int(h * 0.22)), int(w * 0.45), (30.0, 115.0, 245.0), -1)
        leak = cv2.GaussianBlur(leak, (151, 151), 0) * (0.35 if "warm_light_leak" in fx_names else 0.65)
        out = np.clip(out.astype(np.float32) + leak, 0, 255).astype(np.uint8)

    if "contrast_pop_drop" in fx_names and drop_pulse > 0.05:
        f = out.astype(np.float32) / 255.0
        f = np.clip((f - 0.5) * (1.0 + 0.28 * drop_pulse) + 0.5, 0.0, 1.0)
        out = (f * 255.0).astype(np.uint8)

    if "color_strobe_tint" in fx_names:
        phase = int(t * 8.0) % 3
        tint = np.array([[20, 0, 0], [0, 16, 12], [0, 0, 22]][phase], dtype=np.float32)[None, None, :]
        out = np.clip(out.astype(np.float32) + tint * (0.4 + drop_pulse), 0, 255).astype(np.uint8)

    if "vignette_pulse" in fx_names:
        yx, yy = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
        vig = np.clip(1.0 - (0.32 + 0.22 * drop_pulse) * (yx * yx + yy * yy), 0.35, 1.0)[:, :, None]
        out = (out.astype(np.float32) * vig).astype(np.uint8)

    if "crisp_unsharp_hd" in fx_names:
        blur = cv2.GaussianBlur(out, (0, 0), 1.4)
        out = cv2.addWeighted(out, 1.32, blur, -0.32, 0)

    if "film_grain_35mm" in fx_names:
        rng = np.random.default_rng(int(t * 24))
        grain = rng.normal(0, 6.0, (h // 2, w // 2)).astype(np.float32)
        grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_NEAREST)[:, :, None]
        out = np.clip(out.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    return out
