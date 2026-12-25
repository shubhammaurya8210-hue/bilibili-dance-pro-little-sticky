import json
import random
import re
from pathlib import Path
from typing import Any

import requests

from .fx_plugins import ALL_FX_FLAT, ALL_FX_REGISTRY
from .fx_plugins.glitch_cyber import GLITCH_CYBER_FX
from .fx_plugins.light_color_luts import COLOR_LUTS
from .music_matcher import _sample_keyframes_b64

HEAVY_DISTORTION_FX = set(GLITCH_CYBER_FX) | {
    "fisheye_lens_pulse",
    "radial_spin_blur",
    "directional_motion_blur",
    "split_body_mirror_accent",
}

_EDIT_PROFILES = [
    "CapCut Pro",
    "VN Pro",
    "Filmora Pro",
    "After Effects",
    "DaVinci Beat",
    "Premiere Cut",
]
_PACE_ENGINES = [
    "Velocity Snap",
    "Butter Slow-Mo",
    "Beat Stutter",
    "Whip Hyper-Cut",
    "Kinetic Freeze",
    "Reverse Drift",
]
_VISUAL_MOODS = [
    "Dark Gothic",
    "Cyber Neon",
    "Editorial Pop",
    "Retro VHS Phonk",
    "Luxury Gold",
    "Street Contrast",
]

# 6 x 6 x 6 = 216 distinct Pro Dance Editing Styles
STYLE_ARCHETYPES: list[str] = [
    f"{ed} · {pace} · {mood}"
    for ed in _EDIT_PROFILES
    for pace in _PACE_ENGINES
    for mood in _VISUAL_MOODS
]

# 12 genuinely distinct fallback editing blueprints (never repeat back-to-back)
_FALLBACK_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "name": "CapCut Pro · Velocity Snap · Dark Gothic",
        "lut": "gothic_noir_red",
        "intro": ["cinema_letterbox_open", "ramp_in_intro"],
        "buildup": ["handheld_float", "vignette_pulse"],
        "drop_1": ["velocity_ramp", "bass_directional_shake", "neon_body_outline"],
        "chorus": ["halation_bloom_glow", "ghost_clone_echo"],
        "drop_2": ["rgb_chromatic_split", "exposure_beat_flash"],
        "trans": "luma_fade",
    },
    {
        "name": "VN Pro · Butter Slow-Mo · Luxury Gold",
        "lut": "luxury_warm_gold",
        "intro": ["ease_out_zoom_pulse", "warm_light_leak"],
        "buildup": ["pendulum_tilt_swing", "halation_bloom_glow"],
        "drop_1": ["dramatic_slowmo_bridge", "ai_bokeh_spotlight", "anamorphic_lens_flare"],
        "chorus": ["handheld_float", "subject_zoom_pop"],
        "drop_2": ["zoom_through_cut", "contrast_pop_drop"],
        "trans": "film_burn_transition",
    },
    {
        "name": "After Effects · Beat Stutter · Cyber Neon",
        "lut": "cyber_neon_magenta",
        "intro": ["kinetic_hook_text", "micro_static_flicker"],
        "buildup": ["dolly_vertigo_zoom", "electric_edge_spark"],
        "drop_1": ["snare_stutter", "neon_body_outline", "fisheye_lens_pulse"],
        "chorus": ["color_strobe_tint", "split_body_mirror_accent"],
        "drop_2": ["horizontal_glitch_slice", "radial_spin_blur"],
        "trans": "flash_white_black_cut",
    },
    {
        "name": "Filmora Pro · Whip Hyper-Cut · Street Contrast",
        "lut": "high_contrast_street",
        "intro": ["ramp_in_intro", "film_grain_35mm"],
        "buildup": ["perspective_3d_tilt", "contrast_pop_drop"],
        "drop_1": ["whip_pan_swipe", "bw_bg_color_dancer", "directional_motion_blur"],
        "chorus": ["motion_echo_freeze", "ease_out_zoom_pulse"],
        "drop_2": ["micro_spin_snap", "exposure_beat_flash"],
        "trans": "clean_split_accent",
    },
    {
        "name": "DaVinci Beat · Reverse Drift · Retro VHS Phonk",
        "lut": "dark_phonk_moody",
        "intro": ["vhs_scanlines_tracking", "crt_retro_curve"],
        "buildup": ["handheld_float", "vignette_pulse"],
        "drop_1": ["reverse_bounce_micro", "bg_dim_to_black_drop", "bass_directional_shake"],
        "chorus": ["rgb_chromatic_split", "ghost_clone_echo"],
        "drop_2": ["beat_freeze_frame", "wave_ripple_beat"],
        "trans": "luma_fade",
    },
    {
        "name": "Premiere Cut · Kinetic Freeze · Editorial Pop",
        "lut": "vibrant_usa_pop",
        "intro": ["cinema_letterbox_open", "kinetic_hook_text"],
        "buildup": ["ease_out_zoom_pulse", "warm_light_leak"],
        "drop_1": ["beat_freeze_frame", "double_exposure_silhouette", "subject_zoom_pop"],
        "chorus": ["pendulum_tilt_swing", "halation_bloom_glow"],
        "drop_2": ["zoom_through_cut", "anamorphic_lens_flare"],
        "trans": "flash_white_black_cut",
    },
    {
        "name": "CapCut Pro · Butter Slow-Mo · Midnight Velvet",
        "lut": "midnight_blue_velvet",
        "intro": ["smooth_60fps_flow", "vignette_pulse"],
        "buildup": ["dolly_vertigo_zoom", "ai_bokeh_spotlight"],
        "drop_1": ["dramatic_slowmo_bridge", "electric_edge_spark", "micro_spin_snap"],
        "chorus": ["bw_bg_color_dancer", "anamorphic_lens_flare"],
        "drop_2": ["velocity_ramp", "exposure_beat_flash"],
        "trans": "luma_fade",
    },
    {
        "name": "VN Pro · Whip Hyper-Cut · Teal Orange Cinema",
        "lut": "teal_orange_cinema",
        "intro": ["ramp_in_intro", "anamorphic_lens_flare"],
        "buildup": ["handheld_float", "contrast_pop_drop"],
        "drop_1": ["whip_pan_swipe", "subject_zoom_pop", "directional_motion_blur"],
        "chorus": ["perspective_3d_tilt", "warm_light_leak"],
        "drop_2": ["radial_spin_blur", "flash_white_black_cut"],
        "trans": "film_burn_transition",
    },
    {
        "name": "After Effects · Reverse Drift · Y2K Chrome",
        "lut": "y2k_cool_chrome",
        "intro": ["crt_retro_curve", "kinetic_hook_text"],
        "buildup": ["fisheye_lens_pulse", "mirror_kaleidoscope_flash"],
        "drop_1": ["reverse_bounce_micro", "split_body_mirror_accent", "neon_body_outline"],
        "chorus": ["pixel_smear_accent", "ease_out_zoom_pulse"],
        "drop_2": ["rgb_chromatic_split", "clean_split_accent"],
        "trans": "flash_white_black_cut",
    },
    {
        "name": "Filmora Pro · Beat Stutter · Pastel Dream",
        "lut": "pastel_dream_film",
        "intro": ["warm_light_leak", "film_grain_35mm"],
        "buildup": ["pendulum_tilt_swing", "halation_bloom_glow"],
        "drop_1": ["snare_stutter", "ai_bokeh_spotlight", "subject_zoom_pop"],
        "chorus": ["double_exposure_silhouette", "handheld_float"],
        "drop_2": ["zoom_through_cut", "exposure_beat_flash"],
        "trans": "luma_fade",
    },
    {
        "name": "DaVinci Beat · Velocity Snap · Vintage Kodak",
        "lut": "vintage_kodak_2383",
        "intro": ["cinema_letterbox_open", "film_grain_35mm"],
        "buildup": ["ease_out_zoom_pulse", "warm_light_leak"],
        "drop_1": ["velocity_ramp", "motion_echo_freeze", "perspective_3d_tilt"],
        "chorus": ["bw_bg_color_dancer", "halation_bloom_glow"],
        "drop_2": ["micro_spin_snap", "film_burn_transition"],
        "trans": "luma_fade",
    },
    {
        "name": "Premiere Cut · Kinetic Freeze · Neon Cyber",
        "lut": "emerald_shadow_editorial",
        "intro": ["ramp_in_intro", "flash_speed_burst"],
        "buildup": ["dolly_vertigo_zoom", "color_strobe_tint"],
        "drop_1": ["beat_freeze_frame", "bg_dim_to_black_drop", "electric_edge_spark"],
        "chorus": ["ghost_clone_echo", "directional_motion_blur"],
        "drop_2": ["whip_pan_swipe", "exposure_beat_flash"],
        "trans": "clean_split_accent",
    },
]


def _enforce_taste_guardrail(events: list[dict[str, Any]], total_dur: float) -> list[dict[str, Any]]:
    """Ensure valid FX names, clamped times, and max 3 heavy distortion FX overlapping at any timestamp."""
    valid_set = set(ALL_FX_FLAT)
    cleaned: list[dict[str, Any]] = []
    for ev in events:
        fx = str(ev.get("fx") or "").strip()
        if fx not in valid_set:
            continue
        s = max(0.0, min(total_dur - 0.1, float(ev.get("start") or 0.0)))
        e = max(s + 0.15, min(total_dur, float(ev.get("end") or s + 1.2)))
        cleaned.append(
            {
                "phase": str(ev.get("phase") or "chorus"),
                "fx": fx,
                "start": round(s, 3),
                "end": round(e, 3),
                "intensity": round(max(0.3, min(1.4, float(ev.get("intensity") or 1.0))), 2),
            }
        )

    final_events: list[dict[str, Any]] = []
    for ev in cleaned:
        if ev["fx"] not in HEAVY_DISTORTION_FX:
            final_events.append(ev)
            continue
        overlaps_too_much = False
        ts = ev["start"]
        while ts <= ev["end"]:
            cnt = sum(1 for x in final_events if x["fx"] in HEAVY_DISTORTION_FX and x["start"] <= ts <= x["end"])
            if cnt >= 3:
                overlaps_too_much = True
                break
            ts += 0.05
        if not overlaps_too_much:
            final_events.append(ev)
    return final_events


def _deterministic_fallback_script(
    total_dur: float,
    first_drop: float,
    drops: list[float],
    lut: str,
    style_name: str,
    blueprint_idx: int = 0,
) -> dict[str, Any]:
    bp = _FALLBACK_BLUEPRINTS[blueprint_idx % len(_FALLBACK_BLUEPRINTS)]
    chosen_lut = lut if lut in COLOR_LUTS else bp["lut"]
    chosen_style = style_name or bp["name"]
    d1 = min(total_dur * 0.42, max(1.0, first_drop))
    d2 = drops[1] if len(drops) > 1 and drops[1] > d1 + 1.5 else min(total_dur - 1.5, d1 + total_dur * 0.34)
    d3 = min(total_dur, d2 + 2.4)

    events: list[dict[str, Any]] = [
        {"phase": "intro", "fx": "auto_center_track_9x16", "start": 0.0, "end": total_dur, "intensity": 1.0},
        {"phase": "outro", "fx": "crisp_unsharp_hd", "start": 0.0, "end": total_dur, "intensity": 1.0},
        {"phase": "outro", "fx": bp["trans"], "start": max(0.0, total_dur - 1.4), "end": total_dur, "intensity": 1.0},
    ]
    for fx in bp["intro"]:
        events.append({"phase": "intro", "fx": fx, "start": 0.0, "end": min(total_dur, d1 + 0.4), "intensity": 0.95})
    for fx in bp["buildup"]:
        events.append({"phase": "buildup", "fx": fx, "start": max(0.0, d1 * 0.35), "end": d1, "intensity": 0.9})
    for fx in bp["drop_1"]:
        events.append({"phase": "drop_1", "fx": fx, "start": max(0.0, d1 - 0.25), "end": min(total_dur, d1 + 3.0), "intensity": 1.15})
    for fx in bp["chorus"]:
        events.append({"phase": "chorus", "fx": fx, "start": min(total_dur - 0.5, d1 + 1.2), "end": min(total_dur, d2 + 0.3), "intensity": 0.95})
    for fx in bp["drop_2"]:
        events.append({"phase": "drop_2", "fx": fx, "start": d2, "end": d3, "intensity": 1.1})

    return {
        "style_archetype": chosen_style,
        "lut": chosen_lut,
        "hook_caption": "",
        "events": _enforce_taste_guardrail(events, total_dur),
    }


def generate_edit_script(
    video_path: Path,
    dance_info: dict[str, Any],
    match_info: dict[str, Any],
    style_history_path: Path,
    gemini_key: str | None,
    exclude_luts: set[str] | None = None,
    exclude_styles: set[str] | None = None,
) -> dict[str, Any]:
    """Use Gemini Flash as Creative Director across 216+ styles with strict anti-repetition FX history."""
    history = json.loads(style_history_path.read_text(encoding="utf-8")) if style_history_path.exists() else {}
    recent_luts = set(history.get("recent_luts") or []) | set(exclude_luts or set())
    recent_styles = set(history.get("recent_styles") or []) | set(exclude_styles or set())
    recent_fx_sigs = history.get("recent_fx_sigs") or []

    avail_luts = [l for l in COLOR_LUTS.keys() if l not in recent_luts] or list(COLOR_LUTS.keys())
    avail_styles = [s for s in STYLE_ARCHETYPES if s not in recent_styles] or STYLE_ARCHETYPES
    sampled_styles = random.sample(avail_styles, min(18, len(avail_styles)))

    total_dur = float(match_info["target_duration"])
    drops = match_info.get("heavy_drop_times") or [2.0]
    first_drop = float(drops[0])
    bp_idx = len(history.get("recent_styles") or []) + len(exclude_styles or set())

    if not gemini_key:
        return _deterministic_fallback_script(
            total_dur, first_drop, drops, random.choice(avail_luts), sampled_styles[0], blueprint_idx=bp_idx
        )

    frames = _sample_keyframes_b64(video_path, count=8)
    parts: list[dict[str, Any]] = [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in frames]
    prompt = (
        "You are an Elite CapCut Pro / After Effects / VN / Filmora Pro Viral Dance Video Director.\n"
        "IMPORTANT: Every single video MUST have a FRESH, NON-REPETITIVE editing choreography tailored specifically to the dancer's outfit, lighting, steps, and song mood.\n\n"
        f"Video duration: {total_dur}s\n"
        f"Song mood: {match_info.get('vibe')} | Song BPM: {match_info['track'].get('bpm')} | Dance BPM: {dance_info.get('visual_dance_bpm')}\n"
        f"Dance kinetic hit peaks (sec): {dance_info.get('dance_hit_peaks', [])[:15]}\n"
        f"Heavy bass drops (sec): {drops[:12]}\n"
        f"Allowed LUTs (pick ONE fresh LUT NOT recently used): {avail_luts}\n"
        f"Candidate Style Archetypes (pick ONE fresh style or invent a crisp Pro style): {sampled_styles}\n"
        f"DO NOT repeat the previous videos' FX combinations: {recent_fx_sigs[-3:]}\n"
        f"Full 54-Plugin FX Registry:\n{json.dumps(ALL_FX_REGISTRY)}\n\n"
        "CHOREOGRAPHY RULES:\n"
        "1. Structure timeline across phases (intro, buildup, drop_1, chorus, bridge, drop_2, outro).\n"
        "2. Select 10 to 15 diverse FX events ONLY from the 54-Plugin FX Registry above.\n"
        "3. Always include `auto_center_track_9x16` and `crisp_unsharp_hd` across 0..duration.\n"
        "4. Match FX choices to THIS dance's energy & vibe — rotate across ALL 6 categories! Never use the same preset combo on two consecutive videos:\n"
        "   - Time/Velocity: velocity_ramp, beat_freeze_frame, snare_stutter, reverse_bounce_micro, smooth_60fps_flow, flash_speed_burst, ramp_in_intro, dramatic_slowmo_bridge\n"
        "   - Camera: whip_pan_swipe, dolly_vertigo_zoom, pendulum_tilt_swing, micro_spin_snap, perspective_3d_tilt, fisheye_lens_pulse, ease_out_zoom_pulse, handheld_float, bass_directional_shake\n"
        "   - AI Body Mask: bw_bg_color_dancer, ai_bokeh_spotlight, bg_dim_to_black_drop, electric_edge_spark, double_exposure_silhouette, subject_zoom_pop, motion_echo_freeze, split_body_mirror_accent, neon_body_outline, ghost_clone_echo\n"
        "   - Light/Color & Transitions: halation_bloom_glow, anamorphic_lens_flare, warm_light_leak, film_burn_transition, contrast_pop_drop, zoom_through_cut, radial_spin_blur, directional_motion_blur, flash_white_black_cut, cinema_letterbox_open\n"
        "5. NEVER stack more than 3 glitch/distortion effects at the exact same timestamp — keep the dancer ultra-crisp.\n"
        "6. Optionally add a punchy <= 4-word English `hook_caption` (no emojis) with `kinetic_hook_text`, or leave empty.\n"
        '7. Return ONLY valid JSON: {"style_archetype": "...", "lut": "...", "hook_caption": "...", "events": [{"phase": "...", "fx": "...", "start": 0.0, "end": 3.5, "intensity": 1.0}]}\n'
    )
    parts.append({"text": prompt})

    for model in ("gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest"):
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                json={
                    "contents": [{"parts": parts}],
                    "generationConfig": {"temperature": 0.72, "responseMimeType": "application/json"},
                },
                timeout=35,
            )
            if r.status_code == 200:
                raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                data = json.loads(raw)
                lut = data.get("lut") if data.get("lut") in COLOR_LUTS else avail_luts[0]
                style_name = str(data.get("style_archetype") or sampled_styles[0])[:80]
                events = _enforce_taste_guardrail(data.get("events") or [], total_dur)
                if len(events) >= 6:
                    if not any(e["fx"] == "auto_center_track_9x16" for e in events):
                        events.insert(0, {"phase": "intro", "fx": "auto_center_track_9x16", "start": 0.0, "end": total_dur, "intensity": 1.0})
                    print(f"[director] Gemini ({model}) designed '{style_name}' ({lut}, {len(events)} FX)")
                    return {
                        "style_archetype": style_name,
                        "lut": lut,
                        "hook_caption": str(data.get("hook_caption") or "")[:36],
                        "events": events,
                    }
        except Exception as exc:
            print(f"[warn] [director] Gemini {model} failed: {exc}")

    return _deterministic_fallback_script(
        total_dur, first_drop, drops, avail_luts[0], sampled_styles[0], blueprint_idx=bp_idx
    )
