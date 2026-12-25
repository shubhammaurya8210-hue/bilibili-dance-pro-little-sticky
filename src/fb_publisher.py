import re
import time
from pathlib import Path
from typing import Any

import requests

FB_GRAPH_VERSION = "v25.0"


def generate_viral_english_caption(
    bili_title: str,
    style_name: str,
    song_title: str,
    vibe: str,
    gemini_key: str | None,
) -> str:
    """Generate short, engaging Global/USA English caption + 3-5 hashtags via Gemini Flash."""
    prompt = (
        "Write a crisp, viral Facebook Reels caption in natural US English for a dance reel.\n"
        "Requirements:\n"
        "- 1 punchy short line reacting to the beat drop / dance energy.\n"
        "- Followed by a blank line and 3 to 5 relevant English dance/vibe hashtags.\n"
        "- Facebook Policy-Safe: NO engagement bait ('like/comment/share/follow'), NO Chinese characters, NO URLs.\n"
        "- Return ONLY the caption + hashtags.\n\n"
        f"Edit style: {style_name} | Mood: {vibe} | Track: {song_title} | Original note: {bili_title}"
    )

    if gemini_key:
        for model in ("gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest"):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=20,
                )
                if r.status_code == 200:
                    txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    txt = re.sub(r"[\u4e00-\u9fff]+", "", txt)
                    txt = re.sub(r"https?://\S+", "", txt).strip()
                    if len(txt) >= 10:
                        return txt[:1500]
            except Exception:
                pass

    return "That beat drop timing hit different.\n\n#DanceReels #BeatSync #DanceEdit #ViralMoves #DanceVibes"


def _fb_post(url: str, **kwargs: Any) -> dict[str, Any]:
    last_err: Exception | None = None
    for att in range(3):
        try:
            data_arg = kwargs.get("data")
            if hasattr(data_arg, "seek"):
                data_arg.seek(0)
            resp = requests.post(url, **kwargs)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400 or "error" in data:
                msg = (data.get("error") or {}).get("message") or resp.text[:250]
                raise RuntimeError(f"FB HTTP {resp.status_code}: {msg}")
            return data
        except Exception as exc:
            last_err = exc
            if att < 2:
                time.sleep(2 * (att + 1))
    raise RuntimeError(str(last_err))


def publish_reel_to_facebook(page_id: str, page_token: str, video_path: Path, caption: str) -> str:
    """Upload HD Reel to Facebook Page `little sticky` using Reels Resumable Upload API."""
    start = _fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
        data={"upload_phase": "start", "access_token": page_token},
        timeout=30,
    )
    video_id = start.get("video_id")
    upload_url = start.get("upload_url") or f"https://rupload.facebook.com/video-upload/{FB_GRAPH_VERSION}/{video_id}"
    if not video_id:
        raise RuntimeError(f"FB video_reels start missing video_id: {start}")

    file_size = video_path.stat().st_size
    with video_path.open("rb") as fh:
        up = _fb_post(
            upload_url,
            headers={"Authorization": f"OAuth {page_token}", "offset": "0", "file_size": str(file_size)},
            data=fh,
            timeout=300,
        )
    if up.get("success") is False:
        raise RuntimeError(f"FB rupload failed: {up}")

    fin = _fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
        data={
            "upload_phase": "finish",
            "video_id": str(video_id),
            "video_state": "PUBLISHED",
            "description": caption,
            "access_token": page_token,
        },
        timeout=60,
    )
    if fin.get("success") is False:
        raise RuntimeError(f"FB video_reels finish failed: {fin}")
    return str(video_id)


def send_sample_to_telegram(bot_token: str, chat_id: str, video_path: Path, summary_text: str) -> None:
    """Optional mobile preview delivery for 2-sample approval gate."""
    if not bot_token or not chat_id:
        return
    try:
        with video_path.open("rb") as fh:
            resp = requests.post(
                f"https://api.telegram.org/bot{bot_token}/sendVideo",
                data={"chat_id": chat_id, "caption": summary_text[:1024], "supports_streaming": "true"},
                files={"video": (video_path.name, fh, "video/mp4")},
                timeout=180,
            )
        if not resp.ok:
            print(f"[warn] Telegram sendVideo failed ({resp.status_code}): {resp.text[:180]}")
        else:
            print(f"[telegram] Sent sample preview {video_path.name} -> chat {chat_id}")
    except Exception as exc:
        print(f"[warn] Telegram sample preview error: {exc}")
