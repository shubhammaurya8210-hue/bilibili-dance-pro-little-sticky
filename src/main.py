import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .ai_director import generate_edit_script
from .audio_master import master_and_mux_audio
from .bilibili_downloader import download_bilibili_video
from .bilibili_watcher import fetch_latest_bilibili_videos
from .dance_analyzer import analyze_dance_video
from .fb_publisher import generate_viral_english_caption, publish_reel_to_facebook, send_sample_to_telegram
from .fx_engine import render_edited_video
from .music_matcher import match_song_to_dance


def _update_music_and_style_state(
    music_index_path: Path,
    style_history_path: Path,
    song_id: str,
    style_name: str,
    lut_name: str,
    fx_list: list[str] | None = None,
) -> None:
    if music_index_path.exists():
        idx_data = json.loads(music_index_path.read_text(encoding="utf-8"))
        for t in idx_data.get("tracks") or []:
            if t.get("id") == song_id:
                t["use_count"] = int(t.get("use_count") or 0) + 1
        music_index_path.write_text(json.dumps(idx_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    hist = json.loads(style_history_path.read_text(encoding="utf-8")) if style_history_path.exists() else {}
    hist["recent_luts"] = ([*(hist.get("recent_luts") or []), lut_name])[-8:]
    hist["recent_styles"] = ([*(hist.get("recent_styles") or []), style_name])[-20:]
    hist["recent_song_ids"] = ([*(hist.get("recent_song_ids") or []), song_id])[-10:]
    if fx_list:
        sig = sorted(set(x for x in fx_list if x not in ("auto_center_track_9x16", "crisp_unsharp_hd")))
        hist["recent_fx_sigs"] = ([*(hist.get("recent_fx_sigs") or []), sig])[-5:]
    style_history_path.write_text(json.dumps(hist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _mark_bvid_posted(posted_path: Path, uid: str, bvid: str) -> None:
    data = json.loads(posted_path.read_text(encoding="utf-8")) if posted_path.exists() else {"uid": uid, "posted_bvids": []}
    bvids = list(data.get("posted_bvids") or [])
    if bvid not in bvids:
        bvids.append(bvid)
    data["uid"] = uid
    data["posted_bvids"] = bvids[-300:]
    posted_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def process_one_video(
    repo_root: Path,
    video_item: dict[str, Any],
    cookies_txt: str,
    music_mode: str,
    gemini_key: str | None,
    out_mp4: Path,
    exclude_songs: set[str] | None = None,
    exclude_luts: set[str] | None = None,
    exclude_styles: set[str] | None = None,
) -> dict[str, Any]:
    bvid = video_item["bvid"]
    with tempfile.TemporaryDirectory(prefix=f"bili_{bvid}_") as td:
        wdir = Path(td)
        raw_mp4 = download_bilibili_video(bvid, cookies_txt, wdir)
        dance_info = analyze_dance_video(raw_mp4)
        match_info = match_song_to_dance(
            video_path=raw_mp4,
            dance_info=dance_info,
            music_index_path=repo_root / "state" / "music_index.json",
            style_history_path=repo_root / "state" / "style_history.json",
            music_mode=music_mode,
            gemini_key=gemini_key,
            work_dir=wdir,
            exclude_song_ids=exclude_songs,
        )
        edit_script = generate_edit_script(
            video_path=raw_mp4,
            dance_info=dance_info,
            match_info=match_info,
            style_history_path=repo_root / "state" / "style_history.json",
            gemini_key=gemini_key,
            exclude_luts=exclude_luts,
            exclude_styles=exclude_styles,
        )
        silent_mp4 = wdir / "edited_silent.mp4"
        render_edited_video(raw_mp4, silent_mp4, dance_info, match_info, edit_script)
        master_and_mux_audio(
            silent_video_mp4=silent_mp4,
            song_mp3=match_info["mp3_path"],
            hook_start_sec=match_info["hook_start_sec"],
            target_duration=match_info["target_duration"],
            final_mp4=out_mp4,
        )

    caption = generate_viral_english_caption(
        bili_title=video_item.get("title") or "",
        style_name=edit_script["style_archetype"],
        song_title=match_info["track"]["title"],
        vibe=match_info["vibe"],
        gemini_key=gemini_key,
    )
    return {
        "bvid": bvid,
        "title": video_item.get("title") or "",
        "song_id": match_info["track"]["id"],
        "song_title": match_info["track"]["title"],
        "song_bpm": match_info["track"]["bpm"],
        "dance_bpm": dance_info["visual_dance_bpm"],
        "hook_start_sec": match_info["hook_start_sec"],
        "style_archetype": edit_script["style_archetype"],
        "lut": edit_script["lut"],
        "fx_timeline": [ev["fx"] for ev in edit_script.get("events") or []],
        "duration_sec": match_info["target_duration"],
        "caption": caption,
        "output_file": out_mp4.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bilibili -> 216-Style Pro Dance Auto-Editor -> FB Reels")
    parser.add_argument("--mode", choices=["sample", "auto"], default="auto")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--out-dir", default="samples_out")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    uid = os.environ.get("BILIBILI_UID", "3546823809567163").strip() or "3546823809567163"
    cookies_txt = os.environ.get("BILIBILI_COOKIES_TXT", "").strip()
    ac_time = os.environ.get("BILIBILI_AC_TIME_VALUE", "").strip() or None
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    music_mode = os.environ.get("MUSIC_MODE", "TRENDING_GLOBAL").strip() or "TRENDING_GLOBAL"
    auto_publish_fb = os.environ.get("AUTO_PUBLISH_FB", "false").strip().lower() == "true"
    fb_page_id = os.environ.get("FB_PAGE_ID", "").strip()
    fb_token = os.environ.get("FB_PAGE_ACCESS_TOKEN", "").strip()
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if args.mode == "sample":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        videos = fetch_latest_bilibili_videos(
            uid=uid,
            cookies_txt=cookies_txt,
            state_path=repo_root / "state" / "posted_ids.json",
            ac_time_value=ac_time,
            ignore_posted=True,
            limit=max(args.count, 5),
        )[: args.count]

        used_songs: set[str] = set()
        used_luts: set[str] = set()
        used_styles: set[str] = set()
        summaries: list[dict[str, Any]] = []

        for idx, item in enumerate(videos, start=1):
            out_mp4 = out_dir / f"little_sticky_sample_{idx}_{item['bvid']}.mp4"
            info = process_one_video(
                repo_root=repo_root,
                video_item=item,
                cookies_txt=cookies_txt,
                music_mode=music_mode,
                gemini_key=gemini_key,
                out_mp4=out_mp4,
                exclude_songs=used_songs,
                exclude_luts=used_luts,
                exclude_styles=used_styles,
            )
            used_songs.add(info["song_id"])
            used_luts.add(info["lut"])
            used_styles.add(info["style_archetype"])
            summaries.append(info)

            tg_caption = (
                f"Sample #{idx} ({info['bvid']})\n"
                f"Song: {info['song_title']} ({info['song_bpm']} BPM, hook {info['hook_start_sec']}s)\n"
                f"Style: {info['style_archetype']} | LUT: {info['lut']}\n"
                f"FX: {', '.join(info['fx_timeline'][:8])}"
            )
            send_sample_to_telegram(tg_token, tg_chat, out_mp4, tg_caption)

        (out_dir / "sample_report.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[main] Generated {len(summaries)} samples cleanly (AUTO_PUBLISH_FB={auto_publish_fb}, 0 FB uploads).")
        return 0

    unseen = fetch_latest_bilibili_videos(
        uid=uid,
        cookies_txt=cookies_txt,
        state_path=repo_root / "state" / "posted_ids.json",
        ac_time_value=ac_time,
        ignore_posted=False,
        limit=6,
    )
    if not unseen:
        print(f"[main] No new unseen Bilibili videos for UID {uid}.")
        return 0

    if not auto_publish_fb:
        print(f"[main] Found {len(unseen)} new video(s), but AUTO_PUBLISH_FB='false'. Skipping FB publish cleanly.")
        return 0

    if not fb_page_id or not fb_token:
        raise RuntimeError("AUTO_PUBLISH_FB is 'true' but FB_PAGE_ID or FB_PAGE_ACCESS_TOKEN secret is missing.")

    with tempfile.TemporaryDirectory(prefix="auto_out_") as td:
        for item in sorted(unseen, key=lambda x: x["created"]):
            out_mp4 = Path(td) / f"reel_{item['bvid']}.mp4"
            info = process_one_video(
                repo_root=repo_root,
                video_item=item,
                cookies_txt=cookies_txt,
                music_mode=music_mode,
                gemini_key=gemini_key,
                out_mp4=out_mp4,
            )
            fb_id = publish_reel_to_facebook(fb_page_id, fb_token, out_mp4, info["caption"])
            print(f"[ok] Published {item['bvid']} -> Facebook Page {fb_page_id} (Reel ID: {fb_id})")
            _update_music_and_style_state(
                repo_root / "state" / "music_index.json",
                repo_root / "state" / "style_history.json",
                info["song_id"],
                info["style_archetype"],
                info["lut"],
                info["fx_timeline"],
            )
            _mark_bvid_posted(repo_root / "state" / "posted_ids.json", uid, item["bvid"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
