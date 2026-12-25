import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import requests

APPLE_USA_RSS = "https://rss.marketingtools.apple.com/api/v2/us/music/most-played/25/songs.json"
ITUNES_TOP_RSS = "https://itunes.apple.com/us/rss/topsongs/limit=25/json"
EXPLICIT_RE = re.compile(r"\b(explicit|dirty|nsfw|fuck|shit|bitch|nigga|uncensored)\b|\[e\]", re.IGNORECASE)

TRENDING_SEARCH_QUERIES = [
    ("ytsearch8:viral reels dance phonk clean 2026", "dark_phonk"),
    ("ytsearch6:viral tiktok dance pop clean hit", "energetic_pop"),
    ("ytsearch6:cyber edm dance beat drop instrumental", "cyber_edm"),
]
ROYALTY_FREE_QUERIES = [
    ("ytsearch10:NoCopyrightSounds phonk dance release", "dark_phonk"),
    ("ytsearch8:NoCopyrightSounds upbeat electronic pop", "energetic_pop"),
    ("ytsearch6:BreakingCopyright energetic hip hop beat", "hiphop_street"),
]


def _yt_dlp_flat(query: str) -> list[dict[str, str]]:
    cmd = [sys.executable, "-m", "yt_dlp", "--flat-playlist", "--dump-single-json", "--no-warnings", query]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
        out = []
        for e in data.get("entries") or []:
            if e.get("id") and e.get("title"):
                out.append({"title": str(e["title"]), "url": f"https://www.youtube.com/watch?v={e['id']}", "id": str(e["id"])})
        return out
    except Exception:
        return []


def _fetch_apple_chart_queries() -> list[tuple[str, str]]:
    queries: list[tuple[str, str]] = []
    try:
        r = requests.get(APPLE_USA_RSS, timeout=15)
        if r.status_code == 200:
            for row in ((r.json().get("feed") or {}).get("results")) or []:
                if row.get("contentAdvisoryRating") == "Explicit":
                    continue
                name = row.get("name", "")
                artist = row.get("artistName", "")
                if name and artist and not EXPLICIT_RE.search(f"{name} {artist}"):
                    queries.append((f"{artist} - {name} clean audio", "energetic_pop"))
    except Exception as exc:
        print(f"[warn] Apple RSS skipped: {exc}", file=sys.stderr)
    return queries[:10]


def _is_track_clean_gemini(title: str, gemini_key: str | None) -> bool:
    if EXPLICIT_RE.search(title):
        return False
    if not gemini_key:
        return True
    try:
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
            json={
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    f"Is this track title/metadata clean, danceable, and safe for global Facebook Reels "
                                    f"(not explicit/profane and not a poor-quality live/talking video)? "
                                    f"Reply ONLY YES or NO.\nTitle: {title}"
                                )
                            }
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=12,
        )
        if resp.status_code == 200:
            ans = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip().upper()
            return ans.startswith("YES")
    except Exception:
        pass
    return True


def analyze_audio_dsp(mp3_path: Path, default_mood: str) -> dict[str, Any]:
    """Compute BPM, beat grid, <150Hz bass kick drop peaks, and optimal 30s hook start window."""
    y, sr = librosa.load(str(mp3_path), sr=22050, mono=True, duration=210.0)
    dur = float(len(y) / float(sr))
    if dur < 15.0:
        raise RuntimeError(f"Track too short ({dur:.1f}s)")

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]

    # Isolate <150Hz sub-bass kick energy for heavy beat drops
    hop = 512
    stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bass_mask = freqs <= 150.0
    bass_env = np.mean(stft[bass_mask, :], axis=0)
    bass_diff = np.maximum(0.0, np.diff(bass_env, prepend=bass_env[0]))
    thresh = float(np.mean(bass_diff) + 1.5 * np.std(bass_diff))

    drop_times: list[float] = []
    min_gap = 0.45
    for idx, val in enumerate(bass_diff):
        if val >= thresh:
            ts = round(float(librosa.frames_to_time(idx, sr=sr, hop_length=hop)), 3)
            if not drop_times or (ts - drop_times[-1]) >= min_gap:
                drop_times.append(ts)

    # Slide 30s window to find highest combined RMS + bass drop density (never blindly 0:00)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    times_rms = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    win_sec = min(30.0, max(12.0, dur * 0.6))
    best_start = 0.0
    best_score = -1.0
    step_sec = 2.0
    max_start = max(0.0, dur - win_sec - 1.0)
    cur = 4.0 if max_start > 8.0 else 0.0
    while cur <= max_start:
        mask = (times_rms >= cur) & (times_rms <= cur + win_sec)
        e_score = float(np.mean(rms[mask])) if np.any(mask) else 0.0
        drops_in_win = sum(1 for d in drop_times if cur <= d <= cur + win_sec)
        score = e_score * (1.0 + 0.08 * drops_in_win)
        if score > best_score:
            best_score = score
            best_start = cur
        cur += step_sec

    # Snap hook_start slightly before first drop inside that window so buildup lands into drop!
    drops_in_best = [d for d in drop_times if best_start <= d <= best_start + win_sec]
    first_drop_abs = drops_in_best[0] if drops_in_best else best_start + 2.0
    hook_start = max(0.0, round(first_drop_abs - 2.2, 2))
    first_drop_offset = round(max(0.4, first_drop_abs - hook_start), 3)

    return {
        "duration_sec": round(dur, 2),
        "bpm": round(bpm, 2),
        "mood": default_mood,
        "hook_start_sec": hook_start,
        "first_drop_offset_sec": first_drop_offset,
        "beat_times": beat_times,
        "heavy_drop_times": drop_times,
    }


def _download_mp3(url: str, out_mp3: Path) -> Path:
    tmpl = str(out_mp3.with_suffix(".%(ext)s"))
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "192K",
        "--match-filter",
        "duration > 35 & duration < 300",
        "-o",
        tmpl,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 80_000:
        return out_mp3
    raise RuntimeError(f"Audio download failed: {(proc.stderr or proc.stdout)[-160:]}")


def run_music_scout(repo_root: Path, music_mode: str = "TRENDING_GLOBAL", gemini_key: str | None = None, target_count: int = 22) -> None:
    index_path = repo_root / "state" / "music_index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index_data = {"updated_at": None, "release_tag": "music-bank-live", "tracks": []}

    existing_by_id = {t["id"]: t for t in index_data.get("tracks") or []}
    now_iso = datetime.now(timezone.utc).isoformat()
    now_ts = time.time()

    # Prune stale tracks (>= 5 uses AND older than 30 days)
    kept_tracks = []
    for t in existing_by_id.values():
        added_ts = float(t.get("added_ts") or now_ts)
        if int(t.get("use_count") or 0) >= int(t.get("max_uses") or 5) and (now_ts - added_ts) > 30 * 86400:
            continue
        kept_tracks.append(t)
    existing_by_id = {t["id"]: t for t in kept_tracks}

    candidates: list[tuple[dict[str, str], str, str]] = []
    if music_mode == "TRENDING_GLOBAL":
        for q, mood in _fetch_apple_chart_queries():
            for e in _yt_dlp_flat(f"ytsearch1:{q}"):
                candidates.append((e, mood, "TRENDING_GLOBAL"))
        for q, mood in TRENDING_SEARCH_QUERIES:
            for e in _yt_dlp_flat(q):
                candidates.append((e, mood, "TRENDING_GLOBAL"))
    else:
        for q, mood in ROYALTY_FREE_QUERIES:
            for e in _yt_dlp_flat(q):
                candidates.append((e, mood, "ROYALTY_FREE"))

    # Also keep a few clean NCS tracks ready regardless so mode switch works anytime
    if len(candidates) < target_count:
        for q, mood in ROYALTY_FREE_QUERIES[:2]:
            for e in _yt_dlp_flat(q):
                candidates.append((e, mood, "ROYALTY_FREE"))

    added = 0
    release_tag = "music-bank-live"
    # Ensure GitHub Release exists for storing MP3 assets cleanly (zero git bloat)
    rel_check = subprocess.run(["gh", "release", "view", release_tag], capture_output=True, text=True)
    if rel_check.returncode != 0:
        subprocess.run(
            ["gh", "release", "create", release_tag, "--title", "Live Rolling Music Bank", "--notes", "Auto-refreshed music tracks for dance editor."],
            check=False,
        )

    with tempfile.TemporaryDirectory(prefix="music_scout_") as td:
        wdir = Path(td)
        for entry, mood, mode_tag in candidates:
            if added >= target_count:
                break
            tid = f"yt_{entry['id']}"
            if tid in existing_by_id:
                continue
            if not _is_track_clean_gemini(entry["title"], gemini_key):
                continue

            mp3_path = wdir / f"{tid}.mp3"
            try:
                _download_mp3(entry["url"], mp3_path)
                dsp = analyze_audio_dsp(mp3_path, mood)
                up = subprocess.run(
                    ["gh", "release", "upload", release_tag, str(mp3_path), "--clobber"],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if up.returncode != 0:
                    raise RuntimeError(f"gh release upload failed: {up.stderr[-160:]}")

                existing_by_id[tid] = {
                    "id": tid,
                    "title": entry["title"][:120],
                    "mode": mode_tag,
                    "asset_name": mp3_path.name,
                    "added_at": now_iso,
                    "added_ts": int(now_ts),
                    "use_count": 0,
                    "max_uses": 5,
                    **dsp,
                }
                added += 1
                print(f"[music_scout] Indexed {tid} ({dsp['bpm']} BPM, hook={dsp['hook_start_sec']}s, mode={mode_tag})")
            except Exception as exc:
                print(f"[warn] [music_scout] Skipped {tid}: {exc}", file=sys.stderr)
            finally:
                mp3_path.unlink(missing_ok=True)

    index_data["updated_at"] = now_iso
    index_data["release_tag"] = release_tag
    index_data["tracks"] = list(existing_by_id.values())
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[music_scout] Total indexed tracks: {len(index_data['tracks'])} (added {added}).")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_music_scout(
        repo_root=root,
        music_mode=os.environ.get("MUSIC_MODE", "TRENDING_GLOBAL").strip() or "TRENDING_GLOBAL",
        gemini_key=os.environ.get("GEMINI_API_KEY", "").strip() or None,
    )
