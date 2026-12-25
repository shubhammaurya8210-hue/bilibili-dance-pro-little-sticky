import asyncio
import http.cookiejar
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


def parse_netscape_cookies(cookies_txt: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Parse Netscape cookies.txt into key-value dict and Playwright cookie objects."""
    kv: dict[str, str] = {}
    pw_cookies: list[dict[str, Any]] = []
    for raw_line in (cookies_txt or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _flag, path, secure, expires, name, value = parts[:7]
        kv[name] = value
        pw_cookies.append(
            {
                "name": name,
                "value": value,
                "domain": domain if domain.startswith(".") else f".{domain.lstrip('.')}",
                "path": path or "/",
                "secure": secure.upper() == "TRUE",
                "httpOnly": False,
                "sameSite": "Lax",
            }
        )
    return kv, pw_cookies


def load_posted_bvids(state_path: Path) -> set[str]:
    if not state_path.exists():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return set(str(x) for x in (data.get("posted_bvids") or []))
    except Exception:
        return set()


def _layer1_playwright(uid: str, cookies_txt: str, limit: int) -> list[dict[str, Any]]:
    """Layer 1: Headless Chromium intercepts /x/space/wbi/arc/search with real browser WBI signing."""
    from playwright.sync_api import sync_playwright

    _, pw_cookies = parse_netscape_cookies(cookies_txt)
    captured: list[dict[str, Any]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            locale="zh-CN",
            viewport={"width": 1366, "height": 900},
        )
        if pw_cookies:
            context.add_cookies(pw_cookies)

        page = context.new_page()

        def handle_response(resp: Any) -> None:
            if "/x/space/wbi/arc/search" in resp.url or "/x/space/arc/search" in resp.url:
                try:
                    data = resp.json()
                    vlist = (((data.get("data") or {}).get("list") or {}).get("vlist")) or []
                    for v in vlist:
                        if v.get("bvid"):
                            captured.append(
                                {
                                    "bvid": str(v["bvid"]),
                                    "title": str(v.get("title") or "").strip(),
                                    "created": int(v.get("created") or 0),
                                    "length": str(v.get("length") or ""),
                                    "pic": str(v.get("pic") or ""),
                                }
                            )
                except Exception:
                    pass

        page.on("response", handle_response)
        page.goto(f"https://space.bilibili.com/{uid}/video", wait_until="networkidle", timeout=45000)
        time.sleep(random.uniform(2.0, 3.8))
        if not captured:
            page.reload(wait_until="networkidle", timeout=45000)
            time.sleep(2.5)
        browser.close()

    if not captured:
        raise RuntimeError("Layer 1 Playwright did not capture /x/space/wbi/arc/search items")
    captured.sort(key=lambda x: x["created"], reverse=True)
    return captured[:limit]


def _layer2_bilibili_cli(uid: str, cookies_kv: dict[str, str], limit: int) -> list[dict[str, Any]]:
    """Layer 2: bilibili-cli user-videos JSON output."""
    env = os.environ.copy()
    if cookies_kv.get("SESSDATA"):
        env["BILI_SESSDATA"] = cookies_kv["SESSDATA"]
    if cookies_kv.get("bili_jct"):
        env["BILI_JCT"] = cookies_kv["bili_jct"]
    if cookies_kv.get("buvid3"):
        env["BILI_BUVID3"] = cookies_kv["buvid3"]

    cmd = ["bili", "user-videos", str(uid), "--max", str(max(limit, 6)), "--json"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=45)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"Layer 2 bilibili-cli failed ({proc.returncode}): {proc.stderr[-200:]}")

    payload = json.loads(proc.stdout)
    raw_items = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(raw_items, dict):
        raw_items = raw_items.get("vlist") or raw_items.get("items") or raw_items.get("videos") or []
    out: list[dict[str, Any]] = []
    for v in raw_items or []:
        bvid = v.get("bvid")
        if not bvid:
            continue
        out.append(
            {
                "bvid": str(bvid),
                "title": str(v.get("title") or "").strip(),
                "created": int(v.get("created") or v.get("pubdate") or 0),
                "length": str(v.get("length") or v.get("duration") or ""),
                "pic": str(v.get("pic") or ""),
            }
        )
    if not out:
        raise RuntimeError("Layer 2 bilibili-cli returned 0 videos")
    out.sort(key=lambda x: x["created"], reverse=True)
    return out[:limit]


async def _layer3_async(uid: str, cookies_kv: dict[str, str], ac_time_value: str | None, limit: int) -> list[dict[str, Any]]:
    from bilibili_api import Credential, user

    cred = Credential(
        sessdata=cookies_kv.get("SESSDATA", ""),
        bili_jct=cookies_kv.get("bili_jct", ""),
        buvid3=cookies_kv.get("buvid3", ""),
        dedeuserid=cookies_kv.get("DedeUserID", ""),
        ac_time_value=ac_time_value or "",
    )
    if ac_time_value:
        try:
            if await cred.check_refresh():
                await cred.refresh()
                print("[watcher] Layer 3 credential refreshed automatically.")
        except Exception as exc:
            print(f"[warn] Credential refresh skipped: {exc}")

    u = user.User(uid=int(uid), credential=cred)
    out: list[dict[str, Any]] = []
    try:
        dyn = await u.get_dynamics_new()
        for item in dyn.get("items") or []:
            major = ((item.get("modules") or {}).get("module_dynamic") or {}).get("major") or {}
            if major.get("type") == "MAJOR_TYPE_ARCHIVE" and isinstance(major.get("archive"), dict):
                arc = major["archive"]
                if arc.get("bvid"):
                    out.append(
                        {
                            "bvid": str(arc["bvid"]),
                            "title": str(arc.get("title") or "").strip(),
                            "created": int(((item.get("modules") or {}).get("module_author") or {}).get("pub_ts") or 0),
                            "length": str(arc.get("duration_text") or ""),
                            "pic": str(arc.get("cover") or ""),
                        }
                    )
    except Exception:
        pass

    if not out:
        res = await u.get_videos(pn=1, ps=max(limit, 8))
        vlist = ((res.get("list") or {}).get("vlist")) or []
        for v in vlist:
            if v.get("bvid"):
                out.append(
                    {
                        "bvid": str(v["bvid"]),
                        "title": str(v.get("title") or "").strip(),
                        "created": int(v.get("created") or 0),
                        "length": str(v.get("length") or ""),
                        "pic": str(v.get("pic") or ""),
                    }
                )
    if not out:
        raise RuntimeError("Layer 3 bilibili-api-python returned 0 videos")
    out.sort(key=lambda x: x["created"], reverse=True)
    return out[:limit]


def _layer3_bilibili_api(uid: str, cookies_kv: dict[str, str], ac_time_value: str | None, limit: int) -> list[dict[str, Any]]:
    return asyncio.run(_layer3_async(uid, cookies_kv, ac_time_value, limit))


def fetch_latest_bilibili_videos(
    uid: str,
    cookies_txt: str,
    state_path: Path,
    ac_time_value: str | None = None,
    ignore_posted: bool = False,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """3-Layer Bilibili Watcher: Playwright -> bilibili-cli -> bilibili-api-python /dynamic."""
    cookies_kv, _ = parse_netscape_cookies(cookies_txt)
    errors: list[str] = []
    videos: list[dict[str, Any]] = []

    for name, fn in (
        ("Layer 1 (Playwright)", lambda: _layer1_playwright(uid, cookies_txt, limit)),
        ("Layer 2 (bilibili-cli)", lambda: _layer2_bilibili_cli(uid, cookies_kv, limit)),
        ("Layer 3 (bilibili-api-python)", lambda: _layer3_bilibili_api(uid, cookies_kv, ac_time_value, limit)),
    ):
        try:
            time.sleep(random.uniform(0.8, 2.0))
            videos = fn()
            if videos:
                print(f"[watcher] {name} fetched {len(videos)} videos for UID {uid}.")
                break
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            print(f"[warn] [watcher] {name} failed: {exc}")

    if not videos:
        raise RuntimeError("All 3 Bilibili watcher layers failed: " + " | ".join(errors))

    if ignore_posted:
        return videos

    posted = load_posted_bvids(state_path)
    return [v for v in videos if v["bvid"] not in posted]
