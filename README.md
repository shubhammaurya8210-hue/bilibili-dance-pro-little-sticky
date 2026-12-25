# Bilibili (`小雨桑ovo`) → 50+ FX AI Beat-Sync Pro Dance Auto-Editor → Facebook Reels (`little sticky`)

100% Cloud-Native (GitHub Actions Free Public Repo) pipeline with zero laptop storage footprint.

## Components
- **3-Layer Bilibili Watcher (`src/bilibili_watcher.py`)**: Playwright Chromium WBI interception → `bilibili-cli` → `bilibili-api-python` `/dynamic` feed + auto-refresh.
- **3-Layer 1080p Downloader (`src/bilibili_downloader.py`)**: `BBDown` (`-tv`) → `BBDown` (`-app`) → `yt-dlp`.
- **Auto-Refreshing Music Scout (`src/music_scout.py`)**: Trending USA/Global (`TRENDING_GLOBAL`) & Copyright-Free (`ROYALTY_FREE`) tracks indexed with `librosa` BPM, bass drops, and best 30s hook start, stored in GitHub Release `music-bank-live`.
- **AI Dance Analyzer & Matcher (`src/dance_analyzer.py`, `src/music_matcher.py`)**: 33-joint MediaPipe Pose + kinetic peak detection + MediaPipe/rembg segmentation + cross-correlated hook drop sync.
- **AI Creative Director & 50+ FX Engine (`src/ai_director.py`, `src/fx_engine.py`, `src/fx_plugins/`)**: Gemini 2.5 Flash unique `edit_script.json` + 6 modular FX plugins (`time_velocity`, `camera_motion`, `ai_body_mask`, `glitch_cyber`, `light_color_luts` with 12+ LUTs, `transitions_framing`).
- **Mastering & Facebook Reels Publisher (`src/audio_master.py`, `src/fb_publisher.py`)**: `-14 LUFS` mastering, `< 90s` lock, 1080×1920 60fps H.264, zero metadata, Resumable Reels API upload (gated by `AUTO_PUBLISH_FB`).
