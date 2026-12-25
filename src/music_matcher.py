import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


def _sample_keyframes_b64(video_path: Path, count: int = 8) -> list[str]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: list[str] = []
    if total <= 0:
        cap.release()
        return out
    for i in range(count):
        idx = min(total - 1, int((i + 0.5) * total / count))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (360, max(200, int(h * 360 / max(1, w)))))
        ok_jpg, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok_jpg:
            out.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    cap.release()
    return out


def classify_dance_vibe_gemini(video_path: Path, gemini_key: str | None) -> str:
    """Ask Gemini 2.5 Flash to classify dance outfit/mood/vibe from 8 frames."""
    if not gemini_key:
        return "dark_phonk"
    frames = _sample_keyframes_b64(video_path, count=8)
    if not frames:
        return "dark_phonk"

    parts: list[dict[str, Any]] = [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in frames]
    parts.append(
        {
            "text": (
                "Look at these 8 frames of a dance video. Pick the single best matching music mood tag from:\n"
                "dark_phonk, energetic_pop, cyber_edm, hiphop_street, smooth_aesthetic, dramatic_cinematic\n"
                "Reply with ONLY that one exact tag."
            )
        }
    )
    for model in ("gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest"):
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.1}},
                timeout=25,
            )
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip().lower()
                for valid in ("dark_phonk", "energetic_pop", "cyber_edm", "hiphop_street", "smooth_aesthetic", "dramatic_cinematic"):
                    if valid in txt:
                        return valid
        except Exception:
            pass
    return "dark_phonk"


def _bpm_compatibility_score(dance_bpm: float, song_bpm: float) -> tuple[float, float]:
    """Return (score_0_to_1, best_tempo_ratio) considering 1x, 0.5x, and 2x BPM alignment."""
    best_diff = 999.0
    best_ratio = 1.0
    for mult in (1.0, 0.5, 2.0):
        eff = song_bpm * mult
        if eff <= 0:
            continue
        ratio = eff / max(1.0, dance_bpm)
        diff = abs(ratio - 1.0)
        if diff < best_diff:
            best_diff = diff
            best_ratio = ratio
    if best_diff <= 0.06:
        return 1.0 - (best_diff / 0.06) * 0.25, best_ratio
    if best_diff <= 0.15:
        return 0.65 - ((best_diff - 0.06) / 0.09) * 0.35, min(1.06, max(0.94, best_ratio))
    return 0.20, 1.0


def match_song_to_dance(
    video_path: Path,
    dance_info: dict[str, Any],
    music_index_path: Path,
    style_history_path: Path,
    music_mode: str,
    gemini_key: str | None,
    work_dir: Path,
    exclude_song_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Select optimal track matching BPM + vibe, download MP3 from Release, and align hook drop to first dance hit."""
    index_data = json.loads(music_index_path.read_text(encoding="utf-8"))
    tracks = index_data.get("tracks") or []
    if not tracks:
        raise RuntimeError("music_index.json has 0 tracks. Run music_scout.yml first.")

    history = json.loads(style_history_path.read_text(encoding="utf-8")) if style_history_path.exists() else {}
    recent_songs = list(history.get("recent_song_ids") or [])
    last_song = recent_songs[-1] if recent_songs else None
    excluded = set(exclude_song_ids or set())

    vibe = classify_dance_vibe_gemini(video_path, gemini_key)
    dance_bpm = float(dance_info.get("visual_dance_bpm") or 120.0)

    # Filter mode & max reuse (<= 5 uses)
    eligible = [
        t for t in tracks
        if t.get("id") not in excluded
        and int(t.get("use_count") or 0) < int(t.get("max_uses") or 5)
        and (music_mode != "ROYALTY_FREE" or t.get("mode") == "ROYALTY_FREE")
    ]
    if not eligible:
        eligible = [t for t in tracks if t.get("id") not in excluded] or tracks

    scored: list[tuple[float, float, dict[str, Any]]] = []
    for t in eligible:
        bpm_sc, ratio = _bpm_compatibility_score(dance_bpm, float(t.get("bpm") or 120.0))
        mood_sc = 1.0 if t.get("mood") == vibe else 0.55
        reuse_penalty = 0.03 * int(t.get("use_count") or 0)
        total = 0.60 * bpm_sc + 0.40 * mood_sc - reuse_penalty
        scored.append((total, ratio, t))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Avoid repeating exact same song consecutively unless no other track is within 10% score
    chosen_score, chosen_ratio, chosen = scored[0]
    if last_song and chosen["id"] == last_song and len(scored) > 1:
        alt_score, alt_ratio, alt = scored[1]
        if alt_score >= chosen_score * 0.90:
            chosen_score, chosen_ratio, chosen = alt_score, alt_ratio, alt

    # Download chosen MP3 asset from GitHub Release `music-bank-live`
    release_tag = index_data.get("release_tag") or "music-bank-live"
    mp3_path = work_dir / chosen["asset_name"]
    dl = subprocess.run(
        ["gh", "release", "download", release_tag, "--pattern", chosen["asset_name"], "--dir", str(work_dir), "--clobber"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if dl.returncode != 0 or not mp3_path.exists():
        raise RuntimeError(f"Failed downloading {chosen['asset_name']} from release {release_tag}: {dl.stderr[-180:]}")

    # Align song's first heavy drop with dancer's first major kinetic hit peak via hook offset
    hit_peaks = dance_info.get("dance_hit_peaks") or [2.0]
    first_dance_hit = float(hit_peaks[0])
    drop_offset = float(chosen.get("first_drop_offset_sec") or 2.0)
    hook_start = max(0.0, round(float(chosen.get("hook_start_sec") or 0.0) + (drop_offset - first_dance_hit), 3))

    # Clamp micro-tempo adjustment strictly to invisible ±5% range, and ensure < 90s final duration
    tempo_ratio = float(np.clip(chosen_ratio, 0.95, 1.05))
    raw_dur = float(dance_info.get("duration") or 20.0)
    target_duration = min(88.0, round(raw_dur / tempo_ratio, 3))

    # Shift song's beat_times & heavy_drop_times into edited output video timeline coordinates
    beats = [round(b - hook_start, 3) for b in (chosen.get("beat_times") or []) if 0.0 <= (b - hook_start) <= target_duration]
    drops = [round(d - hook_start, 3) for d in (chosen.get("heavy_drop_times") or []) if 0.0 <= (d - hook_start) <= target_duration]

    # Ensure first_dance_hit is always marked as primary drop anchor if drops sparse
    if not drops:
        drops = [round(first_dance_hit, 3)]

    return {
        "track": chosen,
        "vibe": vibe,
        "score": round(chosen_score, 3),
        "mp3_path": mp3_path,
        "hook_start_sec": hook_start,
        "tempo_ratio": round(tempo_ratio, 4),
        "target_duration": target_duration,
        "beat_times": beats,
        "heavy_drop_times": drops,
    }
