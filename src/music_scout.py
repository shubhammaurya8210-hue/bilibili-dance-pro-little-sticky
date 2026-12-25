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
AUDIUS_APP = "LittleStickyDance"
EXPLICIT_RE = re.compile(r"\b(explicit|dirty|nsfw|fuck|shit|bitch|nigga|uncensored)\b|\[e\]", re.IGNORECASE)

AUDIUS_TRENDING_GENRES = [
    ("Electronic", "cyber_edm"),
    ("Pop", "energetic_pop"),
    ("Hip-Hop/Rap", "hiphop_street"),
]
AUDIUS_SEARCH_QUERIES = [
    ("phonk", "dark_phonk"),
    ("dark phonk", "dark_phonk"),
    ("dance pop", "energetic_pop"),
    ("edm drop", "cyber_edm"),
    ("aesthetic beat", "smooth_aesthetic"),
]
SOUNDCLOUD_TRENDING_QUERIES = [
    ("scsearch8:dark phonk drift", "dark_phonk"),
    ("scsearch8:dance pop viral remix", "energetic_pop"),
    ("scsearch6:cyber edm bass drop", "cyber_edm"),
]
SOUNDCLOUD_RF_QUERIES = [
    ("scsearch10:nocopyrightsounds phonk", "dark_phonk"),
    ("scsearch8:nocopyrightsounds electronic dance", "cyber_edm"),
    ("scsearch8:royalty free hip hop beat", "hiphop_street"),
]


def _get_audius_host() -> str:
    try:
        hosts = requests.get("https://api.audius.co", timeout=10).json().get("data") or []
        if hosts:
            return str(hosts[0]).rstrip("/")
    except Exception:
        pass
    return "https://api.audius.co"


def _fetch_audius_candidates(music_mode: str) -> list[dict[str, Any]]:
    host = _get_audius_host()
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_track(t: dict[str, Any], default_mood: str) -> None:
        tid = str(t.get("id") or "")
        title = str(t.get("title") or "").strip()
        artist = str(((t.get("user") or {}).get("name")) or "").strip()
        dur = int(t.get("duration") or 0)
        if not tid or tid in seen or not title or not (35 <= dur <= 320):
            return
        full_title = f"{artist} - {title}" if artist else title
        if EXPLICIT_RE.search(full_title):
            return
        lic = str(t.get("license") or "")
        is_cc = ("CC" in lic.upper()) or ("CREATIVE COMMONS" in lic.upper()) or ("PUBLIC DOMAIN" in lic.upper())
        if music_mode == "ROYALTY_FREE" and not is_cc and "free" not in full_title.lower():
            return
        seen.add(tid)
        candidates.append(
            {
                "id": f"aud_{tid}",
                "title": full_title[:120],
                "url": f"{host}/v1/tracks/{tid}/stream?app_name={AUDIUS_APP}",
                "source": "audius",
                "mood": default_mood,
                "mode": "ROYALTY_FREE" if (music_mode == "ROYALTY_FREE" or is_cc) else "TRENDING_GLOBAL",
            }
        )

    for genre, mood in AUDIUS_TRENDING_GENRES:
        try:
            r = requests.get(
                f"{host}/v1/tracks/trending",
                params={"genre": genre, "limit": 12, "app_name": AUDIUS_APP},
                timeout=15,
            ).json()
            for t in r.get("data") or []:
                _add_track(t, mood)
        except Exception as exc:
            print(f"[warn] Audius trending ({genre}) failed: {exc}", file=sys.stderr)

    for q, mood in AUDIUS_SEARCH_QUERIES:
        try:
            r = requests.get(
                f"{host}/v1/tracks/search",
                params={"query": q, "limit": 8, "app_name": AUDIUS_APP},
                timeout=15,
            ).json()
            for t in r.get("data") or []:
                _add_track(t, mood)
        except Exception as exc:
            print(f"[warn] Audius search ({q}) failed: {exc}", file=sys.stderr)

    return candidates


def _yt_dlp_flat(query: str) -> list[dict[str, str]]:
    cmd = [sys.executable, "-m", "yt_dlp", "--flat-playlist", "--dump-single-json", "--no-warnings", query]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        data = json.loads(proc.stdout)
        out = []
        for e in data.get("entries") or []:
            u = e.get("webpage_url") or e.get("url")
            if e.get("id") and e.get("title") and u:
                out.append({"title": str(e["title"]), "url": str(u), "id": str(e["id"])})
        return out
    except Exception:
        return []


def _fetch_soundcloud_candidates(music_mode: str) -> list[dict[str, Any]]:
    queries = SOUNDCLOUD_RF_QUERIES if music_mode == "ROYALTY_FREE" else SOUNDCLOUD_TRENDING_QUERIES
    if music_mode == "TRENDING_GLOBAL":
        try:
            r = requests.get(APPLE_USA_RSS, timeout=12)
            if r.status_code == 200:
                for row in (((r.json().get("feed") or {}).get("results")) or [])[:6]:
                    if row.get("contentAdvisoryRating") == "Explicit":
                        continue
                    queries = [(f"scsearch1:{row.get('artistName', '')} {row.get('name', '')}", "energetic_pop"), *queries]
        except Exception:
            pass

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q, mood in queries:
        for e in _yt_dlp_flat(q):
            sid = f"sc_{e['id']}"
            if sid in seen or EXPLICIT_RE.search(e["title"]):
                continue
            seen.add(sid)
            out.append(
                {
                    "id": sid,
                    "title": e["title"][:120],
                    "url": e["url"],
                    "source": "yt_dlp",
                    "mood": mood,
                    "mode": "ROYALTY_FREE" if music_mode == "ROYALTY_FREE" else "TRENDING_GLOBAL",
                }
            )
    return out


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
                                    "Is this track title/metadata clean, danceable, and safe for global Facebook Reels "
                                    "(not explicit/profane and not a poor-quality talking podcast)? "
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

    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    times_rms = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    win_sec = min(30.0, max(12.0, dur * 0.6))
    best_start = 0.0
    best_score = -1.0
    cur = 4.0 if dur > win_sec + 10.0 else 0.0
    max_start = max(0.0, dur - win_sec - 1.0)
    while cur <= max_start:
        mask = (times_rms >= cur) & (times_rms <= cur + win_sec)
        e_score = float(np.mean(rms[mask])) if np.any(mask) else 0.0
        drops_in_win = sum(1 for d in drop_times if cur <= d <= cur + win_sec)
        score = e_score * (1.0 + 0.08 * drops_in_win)
        if score > best_score:
            best_score = score
            best_start = cur
        cur += 2.0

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


def _download_candidate_mp3(cand: dict[str, Any], out_mp3: Path) -> Path:
    if cand["source"] == "audius":
        raw = out_mp3.with_suffix(".raw")
        with requests.get(cand["url"], stream=True, timeout=60, allow_redirects=True) as r:
            r.raise_for_status()
            with raw.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw), "-vn", "-ar", "44100", "-ac", "2", "-b:a", "192k", str(out_mp3)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        raw.unlink(missing_ok=True)
        if proc.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 80_000:
            return out_mp3
        raise RuntimeError(f"Audius transcode failed: {proc.stderr[-140:]}")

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
        "duration > 35 & duration < 320",
        "-o",
        tmpl,
        cand["url"],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 80_000:
        return out_mp3
    raise RuntimeError(f"yt-dlp audio download failed: {(proc.stderr or proc.stdout)[-160:]}")


def run_music_scout(repo_root: Path, music_mode: str = "TRENDING_GLOBAL", gemini_key: str | None = None, target_count: int = 24) -> None:
    index_path = repo_root / "state" / "music_index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index_data = {"updated_at": None, "release_tag": "music-bank-live", "tracks": []}

    existing_by_id = {t["id"]: t for t in index_data.get("tracks") or []}
    now_iso = datetime.now(timezone.utc).isoformat()
    now_ts = time.time()

    kept_tracks = []
    for t in existing_by_id.values():
        added_ts = float(t.get("added_ts") or now_ts)
        if int(t.get("use_count") or 0) >= int(t.get("max_uses") or 5) and (now_ts - added_ts) > 30 * 86400:
            continue
        kept_tracks.append(t)
    existing_by_id = {t["id"]: t for t in kept_tracks}

    candidates = _fetch_audius_candidates(music_mode) + _fetch_soundcloud_candidates(music_mode)
    if len(candidates) < target_count:
        candidates.extend(_fetch_audius_candidates("TRENDING_GLOBAL"))
        candidates.extend(_fetch_soundcloud_candidates("ROYALTY_FREE"))

    print(f"[music_scout] Gathered {len(candidates)} candidate tracks (Audius + SoundCloud).")
    added = 0
    release_tag = "music-bank-live"
    rel_check = subprocess.run(["gh", "release", "view", release_tag], capture_output=True, text=True)
    if rel_check.returncode != 0:
        subprocess.run(
            ["gh", "release", "create", release_tag, "--title", "Live Rolling Music Bank", "--notes", "Auto-refreshed music tracks for dance editor."],
            check=False,
        )

    with tempfile.TemporaryDirectory(prefix="music_scout_") as td:
        wdir = Path(td)
        for cand in candidates:
            if added >= target_count:
                break
            tid = cand["id"]
            if tid in existing_by_id:
                continue
            if not _is_track_clean_gemini(cand["title"], gemini_key):
                continue

            mp3_path = wdir / f"{tid}.mp3"
            try:
                _download_candidate_mp3(cand, mp3_path)
                dsp = analyze_audio_dsp(mp3_path, cand["mood"])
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
                    "title": cand["title"],
                    "mode": cand["mode"],
                    "asset_name": mp3_path.name,
                    "added_at": now_iso,
                    "added_ts": int(now_ts),
                    "use_count": 0,
                    "max_uses": 5,
                    **dsp,
                }
                added += 1
                print(f"[music_scout] Indexed {tid} ({dsp['bpm']} BPM, hook={dsp['hook_start_sec']}s, mood={cand['mood']})")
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
