import colorsys
from collections import deque
from typing import Any

import cv2
import numpy as np

AI_BODY_MASK_FX = [
    "neon_body_outline",
    "ghost_clone_echo",
    "bw_bg_color_dancer",
    "ai_bokeh_spotlight",
    "bg_dim_to_black_drop",
    "electric_edge_spark",
    "double_exposure_silhouette",
    "subject_zoom_pop",
    "motion_echo_freeze",
    "split_body_mirror_accent",
]


class BodyMaskEffectsState:
    """Maintains temporal ring buffer for AI ghost trails & freeze-frame echoes."""

    def __init__(self, max_hist: int = 8):
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=max_hist)
        self.frozen_fg: tuple[np.ndarray, np.ndarray] | None = None

    def apply(
        self,
        frame: np.ndarray,
        mask_f32: np.ndarray,
        t: float,
        drop_pulse: float,
        active_fx: list[dict[str, Any]],
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        m = cv2.GaussianBlur(mask_f32, (9, 9), 0)
        m = np.clip((m - 0.35) / 0.40, 0.0, 1.0)
        m3 = m[:, :, None]
        fx_names = {ev["fx"]: ev for ev in active_fx}
        out = frame.copy()

        # Background-altering FX (keep dancer sharp & true-color)
        bg = out.astype(np.float32)
        if "bw_bg_color_dancer" in fx_names:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            bg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.85
        if "ai_bokeh_spotlight" in fx_names:
            bg = cv2.GaussianBlur(bg, (35, 35), 0) * 0.90
        if "bg_dim_to_black_drop" in fx_names:
            dim = 0.25 + 0.50 * (1.0 - drop_pulse)
            bg = bg * dim

        if any(k in fx_names for k in ("bw_bg_color_dancer", "ai_bokeh_spotlight", "bg_dim_to_black_drop")):
            out = np.clip(out.astype(np.float32) * m3 + bg * (1.0 - m3), 0, 255).astype(np.uint8)

        if "double_exposure_silhouette" in fx_names:
            shifted = np.roll(out, shift=int(w * 0.04), axis=1).astype(np.float32)
            out = np.clip(out.astype(np.float32) * 0.82 + shifted * (1.0 - m3) * 0.35, 0, 255).astype(np.uint8)

        if "split_body_mirror_accent" in fx_names:
            mir = cv2.flip(out, 1)
            mir_m = cv2.flip(m, 1)[:, :, None]
            ghost_side = (mir.astype(np.float32) * mir_m * 0.38)
            out = np.clip(out.astype(np.float32) * (1.0 - 0.25 * (1.0 - m3)) + ghost_side * (1.0 - m3), 0, 255).astype(np.uint8)

        if "ghost_clone_echo" in fx_names and len(self.history) >= 3:
            acc = out.astype(np.float32)
            for idx, (hf, hm) in enumerate(list(self.history)[::2][:3]):
                alpha = 0.28 * (1.0 - idx * 0.22)
                hm3 = hm[:, :, None] * (1.0 - m3)
                acc = acc * (1.0 - alpha * hm3) + hf.astype(np.float32) * (alpha * hm3)
            out = np.clip(acc, 0, 255).astype(np.uint8)

        if "motion_echo_freeze" in fx_names:
            if self.frozen_fg is None or drop_pulse > 0.85:
                self.frozen_fg = (frame.copy(), m.copy())
            ff, fm = self.frozen_fg
            fm3 = fm[:, :, None] * (1.0 - m3)
            out = np.clip(out.astype(np.float32) * (1.0 - 0.32 * fm3) + ff.astype(np.float32) * (0.32 * fm3), 0, 255).astype(np.uint8)

        if "subject_zoom_pop" in fx_names and drop_pulse > 0.05:
            scale = 1.0 + 0.07 * drop_pulse
            nh, nw = int(h * scale), int(w * scale)
            big = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            big_m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_LINEAR)
            y0, x0 = (nh - h) // 2, (nw - w) // 2
            fg_crop = big[y0 : y0 + h, x0 : x0 + w]
            m_crop = big_m[y0 : y0 + h, x0 : x0 + w][:, :, None]
            out = np.clip(out.astype(np.float32) * (1.0 - m_crop) + fg_crop.astype(np.float32) * m_crop, 0, 255).astype(np.uint8)

        if "neon_body_outline" in fx_names or "electric_edge_spark" in fx_names:
            dil = cv2.dilate(m, np.ones((11, 11), np.uint8), iterations=1)
            edge = np.clip(dil - m, 0.0, 1.0)
            glow = cv2.GaussianBlur(edge, (21, 21), 0)
            r_f, g_f, b_f = colorsys.hsv_to_rgb((t * 0.45) % 1.0, 0.95, 1.0)
            color_bgr = np.array([b_f * 255.0, g_f * 255.0, r_f * 255.0], dtype=np.float32)
            strength = (0.8 + 0.7 * drop_pulse)
            if "electric_edge_spark" in fx_names:
                noise = (np.random.rand(h, w) > 0.55).astype(np.float32)
                glow = np.clip(glow * (0.65 + 0.75 * noise), 0.0, 1.2)
            neon_layer = glow[:, :, None] * color_bgr * strength
            out = np.clip(out.astype(np.float32) + neon_layer, 0, 255).astype(np.uint8)

        self.history.append((frame.copy(), m.copy()))
        return out
