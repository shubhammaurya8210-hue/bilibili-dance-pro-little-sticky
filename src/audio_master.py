import subprocess
from pathlib import Path


def master_and_mux_audio(
    silent_video_mp4: Path,
    song_mp3: Path,
    hook_start_sec: float,
    target_duration: float,
    final_mp4: Path,
) -> Path:
    """Master selected hook track (-14 LUFS, subtle bass punch, 0.3s fades), lock <90s, and strip all metadata."""
    capped_dur = min(88.0, float(target_duration))
    fade_out_st = max(0.3, capped_dur - 0.35)
    af = (
        f"atrim=start={hook_start_sec:.3f}:duration={capped_dur:.3f},"
        "asetpts=PTS-STARTPTS,"
        "equalizer=f=75:width_type=o:width=1.4:g=2.4,"
        "loudnorm=I=-14:TP=-1.5:LRA=11,"
        "afade=t=in:st=0:d=0.3,"
        f"afade=t=out:st={fade_out_st:.3f}:d=0.35"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_video_mp4),
        "-i",
        str(song_mp3),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fflags",
        "+bitexact",
        "-c:v",
        "copy",
        "-af",
        af,
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-b:a",
        "192k",
        "-t",
        f"{capped_dur:.3f}",
        "-shortest",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not final_mp4.exists() or final_mp4.stat().st_size < 50_000:
        raise RuntimeError(f"Audio mastering mux failed: {(proc.stderr or '')[-300:]}")
    print(f"[audio_master] Mastered {final_mp4.name} ({final_mp4.stat().st_size / 1e6:.2f} MB, {capped_dur:.2f}s, -14 LUFS)")
    return final_mp4
