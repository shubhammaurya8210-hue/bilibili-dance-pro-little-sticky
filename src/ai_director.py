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

STYLE_ARCHETYPES = [
    "Dark Gothic Velocity",
    "Neon Cyber Glow",
    "Clean Editorial Pop",
    "Retro VHS Phonk",
    "Luxury Gold Cinema",
    "High-Energy Street Beat",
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

    # Check overlapping heavy distortion FX on 50ms grid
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
) -> dict[str, Any]:
    d1 = min(total_dur * 0.4, max(1.2, first_drop))
    d2 = drops[1] if len(drops) > 1 and drops[1] > d1 + 1.5 else min(total_dur - 1.5, d1 + total_dur * 0.35)
    events = [
        {"phase": "intro", "fx": "auto_center_track_9x16", "start": 0.0, "end": total_dur, "intensity": 1.0},
        {"phase": "intro", "fx": "cinema_letterbox_open", "start": 0.0, "end": min(total_dur, d1 + 1.0), "intensity": 1.0},
        {"phase": "intro", "fx": "ramp_in_intro", "start": 0.0, "end": d1, "intensity": 0.9},
        {"phase": "buildup", "fx": "handheld_float", "start": 0.0, "end": d1, "intensity": 0.8},
        {"phase": "drop_1", "fx": "velocity_ramp", "start": max(0.0, d1 - 0.5), "end": min(total_dur, d1 + 2.2), "intensity": 1.1},
        {"phase": "drop_1", "fx": "ease_out_zoom_pulse", "start": d1, "end": total_dur, "intensity": 1.0},
        {"phase": "drop_1", "fx": "neon_body_outline", "start": d1, "end": min(total_dur, d1 + 4.5), "intensity": 1.1},
        {"phase": "drop_1", "fx": "bass_directional_shake", "start": d1, "end": min(total_dur, d1 + 3.5), "intensity": 1.0},
        {"phase": "chorus", "fx": "halation_bloom_glow", "start": d1, "end": total_dur, "intensity": 0.85},
        {"phase": "chorus", "fx": "ghost_clone_echo", "start": min(total_dur - 1.0, d1 + 2.0), "end": min(total_dur, d2), "intensity": 0.95},
        {"phase": "drop_2", "fx": "rgb_chromatic_split", "start": d2, "end": min(total_dur, d2 + 2.5), "intensity": 0.9},
        {"phase": "drop_2", "fx": "exposure_beat_flash", "start": d2, "end": min(total_dur, d2 + 1.5), "intensity": 1.0},
        {"phase": "outro", "fx": "crisp_unsharp_hd", "start": 0.0, "end": total_dur, "intensity": 1.0},
        {"phase": "outro", "fx": "luma_fade", "start": 0.0, "end": total_dur, "intensity": 1.0},
    ]
    return {
        "style_archetype": style_name,
        "lut": lut,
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
    """Use Gemini 2.5 Flash as Creative Director to output a unique beat-synced edit_script.json."""
    history = json.loads(style_history_path.read_text(encoding="utf-8")) if style_history_path.exists() else {}
    recent_luts = set(history.get("recent_luts") or []) | set(exclude_luts or set())
    recent_styles = set(history.get("recent_styles") or []) | set(exclude_styles or set())

    avail_luts = [l for l in COLOR_LUTS.keys() if l not in recent_luts] or list(COLOR_LUTS.keys())
    avail_styles = [s for s in STYLE_ARCHETYPES if s not in recent_styles] or STYLE_ARCHETYPES

    total_dur = float(match_info["target_duration"])
    drops = match_info.get("heavy_drop_times") or [2.0]
    first_drop = float(drops[0])

    if not gemini_key:
        return _deterministic_fallback_script(total_dur, first_drop, drops, random.choice(avail_luts), random.choice(avail_styles))

    frames = _sample_keyframes_b64(video_path, count=8)
    parts: list[dict[str, Any]] = [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in frames]
    prompt = (
        "You are a Top Tier-1 CapCut Pro & After Effects Viral Dance Video Director.\n"
        "Create a crisp, high-retention beat-synced editing script JSON for this dance Reel.\n\n"
        f"Video duration: {total_dur}s\n"
        f"Song mood: {match_info.get('vibe')} | BPM: {match_info['track'].get('bpm')}\n"
        f"Dance kinetic peaks (sec): {dance_info.get('dance_hit_peaks', [])[:15]}\n"
        f"Heavy bass drops (sec): {drops[:12]}\n"
        f"Allowed LUTs (pick ONE NOT recently used): {avail_luts}\n"
        f"Allowed Style Archetypes (pick ONE NOT recently used): {avail_styles}\n"
        f"Available FX Registry:\n{json.dumps(ALL_FX_REGISTRY)}\n\n"
        "RULES:\n"
        "1. Divide timeline cleanly into phases (intro, buildup, drop_1, chorus, bridge, drop_2, outro).\n"
        "2. Pick 10 to 14 complementary FX events from the registry ONLY.\n"
        "3. Always include `auto_center_track_9x16` and `crisp_unsharp_hd` across 0..duration.\n"
        "4. Put explosive FX (velocity_ramp, neon_body_outline, ghost_clone_echo, bass_directional_shake, rgb_chromatic_split, exposure_beat_flash) right on heavy bass drops.\n"
        "5. NEVER stack more than 3 glitch/distortion effects at the same time — keep footage sharp & aesthetic.\n"
        "6. Optionally write a short punchy <= 4 word English `hook_caption` (no emojis) and include `kinetic_hook_text`, or leave empty.\n"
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
                    "generationConfig": {"temperature": 0.45, "responseMimeType": "application/json"},
                },
                timeout=35,
            )
            if r.status_code == 200:
                raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                data = json.loads(raw)
                lut = data.get("lut") if data.get("lut") in COLOR_LUTS else avail_luts[0]
                style_name = str(data.get("style_archetype") or avail_styles[0])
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

    return _deterministic_fallback_script(total_dur, first_drop, drops, avail_luts[0], avail_styles[0])
