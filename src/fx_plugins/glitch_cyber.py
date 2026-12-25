from typing import Any

import cv2
import numpy as np

GLITCH_CYBER_FX = [
    "rgb_chromatic_split",
    "horizontal_glitch_slice",
    "vhs_scanlines_tracking",
    "crt_retro_curve",
    "pixel_smear_accent",
    "wave_ripple_beat",
    "mirror_kaleidoscope_flash",
    "micro_static_flicker",
]


def apply_glitch_cyber(
    frame: np.ndarray,
    t: float,
    drop_pulse: float,
    active_fx: list[dict[str, Any]],
) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    fx_names = {ev["fx"]: ev for ev in active_fx}

    if "rgb_chromatic_split" in fx_names:
        inten = float(fx_names["rgb_chromatic_split"].get("intensity", 1.0))
        shift = max(4, int(round((7 + 14 * drop_pulse) * inten)))
        b, g, r = cv2.split(out)
        r = np.roll(r, shift, axis=1)
        b = np.roll(b, -shift, axis=1)
        out = cv2.merge([b, g, r])

    if "horizontal_glitch_slice" in fx_names:
        rng = np.random.default_rng(int(t * 30))
        for _ in range(6):
            y0 = int(rng.integers(0, max(1, h - 40)))
            bh = int(rng.integers(8, 36))
            dx = int(rng.integers(-32, 33))
            out[y0 : y0 + bh] = np.roll(out[y0 : y0 + bh], dx, axis=1)

    if "vhs_scanlines_tracking" in fx_names:
        lines = np.ones((h, 1, 1), dtype=np.float32)
        lines[::3] = 0.82
        out = np.clip(out.astype(np.float32) * lines, 0, 255).astype(np.uint8)
        bar_y = int((t * 180) % max(1, h - 24))
        out[bar_y : bar_y + 18] = np.roll(out[bar_y : bar_y + 18], 10, axis=1)

    if "crt_retro_curve" in fx_names:
        yx, yy = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
        r2 = yx * yx + yy * yy
        ux = ((yx * (1.0 + 0.08 * r2) + 1.0) * 0.5 * (w - 1)).astype(np.float32)
        uy = ((yy * (1.0 + 0.08 * r2) + 1.0) * 0.5 * (h - 1)).astype(np.float32)
        out = cv2.remap(out, ux, uy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    if "pixel_smear_accent" in fx_names:
        cut = int(h * 0.72)
        streak = np.repeat(out[cut : cut + 1], h - cut, axis=0)
        out[cut:] = cv2.addWeighted(out[cut:], 0.65, streak, 0.35, 0)

    if "wave_ripple_beat" in fx_names and drop_pulse > 0.05:
        yy, yx = np.mgrid[0:h, 0:w].astype(np.float32)
        offset_x = (np.sin(yy / 22.0 + t * 18.0) * 10.0 * drop_pulse).astype(np.float32)
        out = cv2.remap(out, np.clip(yx + offset_x, 0, w - 1), yy, interpolation=cv2.INTER_LINEAR)

    if "mirror_kaleidoscope_flash" in fx_names:
        ev = fx_names["mirror_kaleidoscope_flash"]
        if (t - ev["start"]) <= 0.25:
            half_w = w // 2
            left = out[:, :half_w]
            out[:, half_w : half_w * 2] = cv2.flip(left, 1)

    if "micro_static_flicker" in fx_names:
        rng = np.random.default_rng(int(t * 60))
        grain = rng.normal(0, 14.0, (h // 2, w // 2, 1)).astype(np.float32)
        grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_NEAREST)[:, :, None]
        out = np.clip(out.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    return out
