import os
import shutil
import subprocess
import sys
from pathlib import Path

from .bilibili_watcher import parse_netscape_cookies


def _find_bbdown_binary() -> str | None:
    for candidate in ("BBDownNext", "BBDown", "/usr/local/bin/BBDown", "/tmp/bin/BBDown"):
        found = shutil.which(candidate) if "/" not in candidate else (candidate if Path(candidate).exists() else None)
        if found:
            return found
    return None


def _run_bbdown(binary: str, bvid: str, out_dir: Path, api_flag: str, cookie_header: str) -> Path:
    url = f"https://www.bilibili.com/video/{bvid}"
    cmd = [
        binary,
        api_flag,
        "-mt",
        "--work-dir",
        str(out_dir),
        "-F",
        f"{bvid}",
        url,
    ]
    if cookie_header and api_flag != "-tv":
        cmd.extend(["-c", cookie_header])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    mp4s = sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
    if proc.returncode == 0 and mp4s and mp4s[0].stat().st_size > 100_000:
        return mp4s[0]
    raise RuntimeError(f"BBDown {api_flag} failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-240:]}")


def _run_yt_dlp(bvid: str, cookies_file: Path | None, out_dir: Path) -> Path:
    url = f"https://www.bilibili.com/video/{bvid}"
    out_tmpl = str(out_dir / f"{bvid}.%(ext)s")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--add-header",
        "Referer:https://www.bilibili.com",
        "-f",
        "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "--retries",
        "3",
        "-o",
        out_tmpl,
        url,
    ]
    if cookies_file and cookies_file.exists():
        cmd[3:3] = ["--cookies", str(cookies_file)]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    mp4s = sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
    if proc.returncode == 0 and mp4s and mp4s[0].stat().st_size > 100_000:
        return mp4s[0]
    raise RuntimeError(f"yt-dlp failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-240:]}")


def download_bilibili_video(bvid: str, cookies_txt: str, work_dir: Path) -> Path:
    """3-Layer 1080p Bilibili Downloader: BBDown TV API -> BBDown APP API -> yt-dlp + cookies."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cookies_kv, _ = parse_netscape_cookies(cookies_txt)
    cookie_header = "; ".join(f"{k}={v}" for k, v in cookies_kv.items() if k in ("SESSDATA", "bili_jct", "buvid3", "DedeUserID"))
    cookies_file = work_dir / "cookies.txt"
    if cookies_txt.strip():
        cookies_file.write_text(cookies_txt, encoding="utf-8")

    bb = _find_bbdown_binary()
    errors: list[str] = []

    if bb:
        for layer_name, api_flag in (("Layer 1 (BBDown -tv)", "-tv"), ("Layer 2 (BBDown -app)", "-app")):
            layer_dir = work_dir / f"dl_{api_flag.strip('-')}"
            layer_dir.mkdir(parents=True, exist_ok=True)
            try:
                path = _run_bbdown(bb, bvid, layer_dir, api_flag, cookie_header)
                print(f"[downloader] {layer_name} downloaded {bvid} ({path.stat().st_size / 1e6:.2f} MB)")
                return path
            except Exception as exc:
                errors.append(f"{layer_name}: {exc}")
                print(f"[warn] [downloader] {layer_name} failed: {exc}")
    else:
        errors.append("BBDown binary not found in PATH")

    yt_dir = work_dir / "dl_ytdlp"
    yt_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = _run_yt_dlp(bvid, cookies_file if cookies_txt.strip() else None, yt_dir)
        print(f"[downloader] Layer 3 (yt-dlp) downloaded {bvid} ({path.stat().st_size / 1e6:.2f} MB)")
        return path
    except Exception as exc:
        errors.append(f"Layer 3 (yt-dlp): {exc}")
        raise RuntimeError("All 3 Bilibili download layers failed: " + " | ".join(errors))
