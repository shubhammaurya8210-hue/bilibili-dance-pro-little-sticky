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

AUDIUS_APP = "LittleStickyDance"
EXPLICIT_RE = re.compile(r"\b(explicit|dirty|nsfw|fuck|shit|bitch|nigga|uncensored)\b|\[e\]", re.IGNORECASE)
HOLIDAY_RE = re.compile(
    r"\b(christmas|xmas|jingle|santa|mistletoe|snowman|reindeer|silent night|wonderful time|let it snow|sleigh)\b",
    re.IGNORECASE,
)

ITUNES_CHART_URLS = [
    ("https://itunes.apple.com/us/rss/topsongs/limit=20/genre=17/json", "cyber_edm"),
    ("https://itunes.apple.com/gb/rss/topsongs/limit=20/genre=17/json", "energetic_pop"),
    ("https://itunes.apple.com/au/rss/topsongs/limit=15/genre=17/json", "energetic_pop"),
    ("https://itunes.apple.com/us/rss/topsongs/limit=15/genre=7/json", "cyber_edm"),
    ("https://itunes.apple.com/us/rss/topsongs/limit=15/genre=18/json", "hiphop_street"),
]

SOUNDCLOUD_TRENDING_QUERIES = [
    ("scsearch6:viral tiktok dance remix", "energetic_pop"),
    ("scsearch6:brazilian phonk drift viral", "dark_phonk"),
    ("scsearch6:house dance club hit remix", "cyber_edm"),
    ("scsearch6:afrobeats amapiano dance hit", "smooth_aesthetic"),
    ("scsearch5:jersey club dance beat", "hiphop_street"),
    ("scsearch5:english pop dance sped up", "energetic_pop"),
    ("scsearch5:dark phonk bass drop", "dark_phonk"),
    ("scsearch5:trap beat viral dance", "hiphop_street"),
]
SOUNDCLOUD_RF_QUERIES = [
    ("scsearch10:nocopyrightsounds phonk", "dark_phonk"),
    ("scsearch8:nocopyrightsounds electronic dance", "cyber_edm"),
    ("scsearch8:royalty free hip hop beat", "hiphop_street"),
]

AUDIUS_TRENDING_GENRES = [
    ("Electronic", "cyber_edm"),
    ("Hip-Hop/Rap", "hiphop_street"),
    ("Dance & EDM", "cyber_edm"),
    ("Pop", "energetic_pop"),
]
AUDIUS_SEARCH_QUERIES = [
    ("phonk drift", "dark_phonk"),
    ("dance remix", "energetic_pop"),
    ("house club", "cyber_edm"),
    ("amapiano afrobeats", "smooth_aesthetic"),
]


def _get_audius_host() -> str:
    try:
        hosts = requests.get("https://api.audius.co", timeout=10).json().get("data") or []
        if hosts:
            return str(hosts[0]).rstrip("/")
    except Exception:
        pass
    return "https://api.audius.co"


def _fetch_audius_candidates(music_mode: str, min_plays: int = 400) -> list[dict[str, Any]]:
    host = _get_audius_host()
    raw_items: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()

    def _add_track(t: dict[str, Any], default_mood: str) -> None:
        tid = str(t.get("id") or "")
        title = str(t.get("title") or "").strip()
        artist = str(((t.get("user") or {}).get("name")) or "").strip()
        dur = int(t.get("duration") or 0)
        plays = int(t.get("play_count") or 0)
        if not tid or tid in seen or not title or not (35 <= dur <= 320):
            return
        if plays < min_plays:
            return
        full_title = f"{artist} - {title}" if artist else title
        if EXPLICIT_RE.search(full_title) or HOLIDAY_RE.search(full_title):
            return
        lic = str(t.get("license") or "")
        is_cc = ("CC" in lic.upper()) or ("CREATIVE COMMONS" in lic.upper()) or ("PUBLIC DOMAIN" in lic.upper())
        if music_mode == "ROYALTY_FREE" and not is_cc and "free" not in full_title.lower():
            return
        seen.add(tid)
        raw_items.append(
            (
                plays,
                {
                    "id": f"aud_{tid}",
                    "title": full_title[:120],
                    "url": f"{host}/v1/tracks/{tid}/stream?app_name={AUDIUS_APP}",
                    "source": "audius",
                    "mood": default_mood,
                    "mode": "ROYALTY_FREE" if (music_mode == "ROYALTY_FREE" or is_cc) else "TRENDING_GLOBAL",
                },
            )
        )

    for genre, mood in AUDIUS_TRENDING_GENRES:
        try:
            r = requests.get(
                f"{host}/v1/tracks/trending",
                params={"genre": genre, "time": "week", "limit": 15, "app_name": AUDIUS_APP},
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
                params={"query": q, "limit": 10, "app_name": AUDIUS_APP},
                timeout=15,
            ).json()
            for t in r.get("data") or []:
                _add_track(t, mood)
        except Exception as exc:
            print(f"[warn] Audius search ({q}) failed: {exc}", file=sys.stderr)

    raw_items.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in raw_items]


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


def _fetch_itunes_chart_queries() -> list[tuple[str, str]]:
    chart_queries: list[tuple[str, str]] = []
    seen_songs: set[str] = set()
    for url, mood in ITUNES_CHART_URLS:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
            if r.status_code != 200:
                continue
            entries = (r.json().get("feed") or {}).get("entry") or []
            for e in entries[:8]:
                artist = str(((e.get("im:artist") or {}).get("label")) or "").strip()
                name = str(((e.get("im:name") or {}).get("label")) or "").strip()
                combo = f"{artist} {name}".strip()
                if not combo or combo.lower() in seen_songs:
                    continue
                if EXPLICIT_RE.search(combo) or HOLIDAY_RE.search(combo):
                    continue
                seen_songs.add(combo.lower())
                chart_queries.append((f"scsearch2:{combo}", mood))
        except Exception as exc:
            print(f"[warn] iTunes chart fetch failed ({url}): {exc}", file=sys.stderr)
    return chart_queries[:18]


def _fetch_soundcloud_candidates(music_mode: str) -> list[dict[str, Any]]:
    if music_mode == "ROYALTY_FREE":
        queries = list(SOUNDCLOUD_RF_QUERIES)
    else:
        chart_qs = _fetch_itunes_chart_queries()
        queries = []
        for idx in range(max(len(chart_qs), len(SOUNDCLOUD_TRENDING_QUERIES))):
            if idx < len(chart_qs):
                queries.append(chart_qs[idx])
            if idx < len(SOUNDCLOUD_TRENDING_QUERIES):
                queries.append(SOUNDCLOUD_TRENDING_QUERIES[idx])

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q, mood in queries:
        for e in _yt_dlp_flat(q):
            sid = f"sc_{e['id']}"
            title = e["title"]
            if sid in seen or EXPLICIT_RE.search(title) or HOLIDAY_RE.search(title):
                continue
            seen.add(sid)
            out.append(
                {
                    "id": sid,
                    "title": title[:120],
                    "url": e["url"],
                    "source": "yt_dlp",
                    "mood": mood,
                    "mode": "ROYALTY_FREE" if music_mode == "ROYALTY_FREE" else "TRENDING_GLOBAL",
                }
            )
    return out


def _is_track_clean_gemini(title: str, gemini_key: str | None) -> bool:
    if EXPLICIT_RE.search(title) or HOLIDAY_RE.search(title):
        return False
    if not gemini_key:
        return True
    try:
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
            json={
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    f"Track title: '{title}'. Reply ONLY 'YES' if this is an energetic, globally appealing "
                                    "dance/pop/phonk/EDM/hip-hop/afrobeats track suitable for a viral dance reel (NOT podcast, "
                                    "NOT heavy explicit profanity, NOT slow Christmas/lullaby). Otherwise reply 'NO'."
                                )
                            }
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=10,
        )
        if r.status_code == 200:
            ans = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip().upper()
            return "NO" not in ans
    except Exception:
        pass
    return True


def analyze_audio_dsp(mp3_path: Path, default_mood: str) -> dict[str, Any]:
    """Extract BPM, beat timestamps, heavy drop peaks, and most energetic chorus hook window using librosa."""
    y, sr = librosa.load(str(mp3_path), sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))
    if duration < 20.0:
        raise ValueError(f"Track too short ({duration:.1f}s)")

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]

    S = np.abs(librosa.stft(y))
    bass_bins = max(4, int(150 * S.shape[0] / (sr / 2)))
    bass_energy = np.mean(S[:bass_bins, :], axis=0)
    bass_times = librosa.frames_to_time(np.arange(len(bass_energy)), sr=sr)
    thresh = float(np.percentile(bass_energy, 82))
    drops: list[float] = []
    last_d = -999.0
    for idx in np.where(bass_energy >= thresh)[0]:
        t = float(bass_times[idx])
        if t - last_d >= 0.45:
            drops.append(round(t, 3))
            last_d = t

    rms = librosa.feature.rms(y=y)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
    win_sec = min(20.0, duration * 0.45)
    hop_dt = float(rms_times[1] - rms_times[0]) if len(rms_times) > 1 else 0.023
    win_frames = max(10, int(win_sec / hop_dt))
    start_idx = min(len(rms) - 1, int((duration * 0.08) / hop_dt))
    end_limit = max(start_idx + 1, len(rms) - win_frames)

    best_idx = start_idx
    best_sum = -1.0
    csum = np.cumsum(np.insert(rms, 0, 0.0))
    for i in range(start_idx, end_limit):
        s_val = float(csum[i + win_frames] - csum[i])
        if s_val > best_sum:
            best_sum = s_val
            best_idx = i

    hook_start = round(float(rms_times[best_idx]), 3)
    first_drop_in_hook = next((round(d - hook_start, 3) for d in drops if d >= hook_start + 0.5), 2.0)

    return {
        "duration_sec": round(duration, 2),
        "bpm": round(bpm, 2),
        "mood": default_mood,
        "hook_start_sec": hook_start,
        "first_drop_offset_sec": round(max(0.4, min(6.0, first_drop_in_hook)), 3),
        "beat_times": beat_times,
        "heavy_drop_times": drops,
    }


def _download_candidate_mp3(cand: dict[str, Any], out_mp3: Path) -> Path:
    if cand["source"] == "audius":
        with requests.get(cand["url"], stream=True, timeout=60, allow_redirects=True) as r:
            r.raise_for_status()
            with out_mp3.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        if out_mp3.exists() and out_mp3.stat().st_size > 80_000:
            return out_mp3
        raise RuntimeError("Audius stream returned empty/small file")

    tmpl = str(out_mp3.with_suffix(".%(ext)s"))
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "0",
        "--no-playlist",
        "--no-warnings",
        "-o",
        tmpl,
        cand["url"],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 80_000:
        return out_mp3
    raise RuntimeError(f"yt-dlp audio download failed: {(proc.stderr or proc.stdout)[-160:]}")


def run_music_scout(repo_root: Path, music_mode: str = "TRENDING_GLOBAL", gemini_key: str | None = None, target_count: int = 30) -> None:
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
        title_str = str(t.get("title") or "")
        if int(t.get("use_count") or 0) >= int(t.get("max_uses") or 5) and (now_ts - added_ts) > 30 * 86400:
            continue
        if HOLIDAY_RE.search(title_str):
            continue
        kept_tracks.append(t)
    existing_by_id = {t["id"]: t for t in kept_tracks}

    sc_cands = _fetch_soundcloud_candidates(music_mode)
    aud_cands = _fetch_audius_candidates(music_mode, min_plays=400)
    candidates = sc_cands + aud_cands
    if len(candidates) < target_count:
        candidates.extend(_fetch_audius_candidates("TRENDING_GLOBAL", min_plays=150))
        candidates.extend(_fetch_soundcloud_candidates("ROYALTY_FREE"))

    print(f"[music_scout] Gathered {len(candidates)} candidate tracks (SoundCloud/Charts={len(sc_cands)}, Audius={len(aud_cands)}).")
    added = 0
    release_tag = "music-bank-live"
    rel_check = subprocess.run(["gh", "release", "view", release_tag], capture_output=True, text=True)
    if rel_check.returncode != 0:
        subprocess.run(
            ["gh", "release", "create", release_tag, "--title", "Live Rolling Music Bank", "--notes", "Auto-refreshed global trending dance music bank."],
            check=False,
        )

    with tempfile.TemporaryDirectory(prefix="music_scout_") as td:
        wdir = Path(td)
        for cand in candidates:
            if added >= target_count or len(existing_by_id) >= 40:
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
                print(f"[music_scout] Indexed {tid} ({dsp['bpm']} BPM, hook={dsp['hook_start_sec']}s, mood={cand['mood']}) -> {cand['title'][:50]}")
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
