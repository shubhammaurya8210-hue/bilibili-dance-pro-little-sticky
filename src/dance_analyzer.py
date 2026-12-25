import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import librosa
import mediapipe as mp
import numpy as np


def _extract_audio_bpm(video_path: Path) -> float:
    with tempfile.TemporaryDirectory(prefix="aud_bpm_") as td:
        wav = Path(td) / "orig.wav"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ar", "22050", "-ac", "1", str(wav)],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0 or not wav.exists():
            return 120.0
        try:
            y, sr = librosa.load(str(wav), sr=22050, mono=True, duration=90.0)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            bpm = float(np.atleast_1d(tempo)[0])
            return round(bpm, 2) if 60.0 <= bpm <= 190.0 else 120.0
        except Exception:
            return 120.0


def analyze_dance_video(video_path: Path) -> dict[str, Any]:
    """Analyze 33 MediaPipe Pose landmarks, kinetic hit peaks, dance BPM, and smoothed dancer center box."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / src_fps if total_frames > 0 else 0.0

    # Sample at ~15 fps for fast, accurate pose & kinetic hit peak detection on CPU
    stride = max(1, int(round(src_fps / 15.0)))
    key_indices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26]  # shoulders, elbows, wrists, hips, knees

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    sample_times: list[float] = []
    centers_x: list[float] = []
    centers_y: list[float] = []
    bboxes: list[list[float]] = []
    prev_pts: np.ndarray | None = None
    prev_vel: np.ndarray | None = None
    kinetic_acc: list[float] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            t = frame_idx / src_fps
            sample_times.append(t)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                pts = np.array([[lms[k].x, lms[k].y] for k in key_indices], dtype=np.float32)
                xs = [lms[k].x for k in range(33) if lms[k].visibility > 0.35]
                ys = [lms[k].y for k in range(33) if lms[k].visibility > 0.35]
                cx = float(np.clip(np.mean(xs) if xs else 0.5, 0.2, 0.8))
                cy = float(np.clip(np.mean(ys) if ys else 0.48, 0.2, 0.78))
                x0, x1 = (min(xs), max(xs)) if xs else (0.25, 0.75)
                y0, y1 = (min(ys), max(ys)) if ys else (0.15, 0.90)
                bboxes.append([round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)])

                if prev_pts is not None:
                    vel = (pts - prev_pts) * (src_fps / stride)
                    if prev_vel is not None:
                        acc = float(np.mean(np.linalg.norm(vel - prev_vel, axis=1)))
                    else:
                        acc = float(np.mean(np.linalg.norm(vel, axis=1)))
                    kinetic_acc.append(acc)
                    prev_vel = vel
                else:
                    kinetic_acc.append(0.0)
                prev_pts = pts
            else:
                cx = centers_x[-1] if centers_x else 0.5
                cy = centers_y[-1] if centers_y else 0.48
                bboxes.append(bboxes[-1] if bboxes else [0.25, 0.15, 0.75, 0.90])
                kinetic_acc.append(0.0)

            centers_x.append(cx)
            centers_y.append(cy)
        frame_idx += 1

    cap.release()
    pose.close()

    if not sample_times:
        raise RuntimeError("No frames decoded for pose analysis")

    # Smooth center trajectory so camera tracking glides without jitter
    win = min(11, len(centers_x) | 1)
    if win >= 3:
        kernel = np.ones(win, dtype=np.float32) / win
        smooth_cx = np.convolve(np.pad(centers_x, win // 2, mode="edge"), kernel, mode="valid")
        smooth_cy = np.convolve(np.pad(centers_y, win // 2, mode="edge"), kernel, mode="valid")
    else:
        smooth_cx, smooth_cy = np.array(centers_x), np.array(centers_y)

    # Detect dance hit peaks (sharp snap / direction reversals)
    acc_arr = np.array(kinetic_acc, dtype=np.float32)
    thresh = float(np.mean(acc_arr) + 0.95 * np.std(acc_arr)) if len(acc_arr) > 3 else 0.5
    hit_peaks: list[float] = []
    for i in range(1, len(acc_arr) - 1):
        if acc_arr[i] >= thresh and acc_arr[i] >= acc_arr[i - 1] and acc_arr[i] >= acc_arr[i + 1]:
            ts = round(float(sample_times[i]), 3)
            if not hit_peaks or (ts - hit_peaks[-1]) >= 0.45:
                hit_peaks.append(ts)
    if not hit_peaks:
        hit_peaks = [round(min(2.2, duration * 0.2), 3)]

    audio_bpm = _extract_audio_bpm(video_path)
    # Periodicity from kinetic acceleration peaks
    if len(hit_peaks) >= 4:
        intervals = np.diff(hit_peaks)
        med = float(np.median(intervals))
        pose_bpm = 60.0 / med if 0.25 <= med <= 1.2 else audio_bpm
        while pose_bpm < 80:
            pose_bpm *= 2.0
        while pose_bpm > 175:
            pose_bpm /= 2.0
        visual_bpm = round(0.70 * audio_bpm + 0.30 * pose_bpm, 2)
    else:
        visual_bpm = audio_bpm

    return {
        "src_fps": round(src_fps, 3),
        "src_frames": frame_idx,
        "duration": round(duration or (frame_idx / src_fps), 3),
        "visual_dance_bpm": visual_bpm,
        "audio_bpm": audio_bpm,
        "dance_hit_peaks": hit_peaks,
        "sample_times": [round(t, 3) for t in sample_times],
        "center_x": [round(float(x), 4) for x in smooth_cx[: len(sample_times)]],
        "center_y": [round(float(y), 4) for y in smooth_cy[: len(sample_times)]],
        "bboxes": bboxes,
    }


class DancerMaskExtractor:
    """Per-frame foreground dancer alpha mask using MediaPipe Selfie Segmentation + rembg ONNX fallback."""

    def __init__(self, use_rembg_fallback: bool = True):
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.use_rembg_fallback = use_rembg_fallback
        self._rembg_session: Any = None

    def get_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.seg.process(rgb)
        if res.segmentation_mask is not None:
            mask = np.asarray(res.segmentation_mask, dtype=np.float32)
            area = float(np.mean(mask > 0.5))
            if 0.03 <= area <= 0.88:
                return mask

        if self.use_rembg_fallback:
            try:
                from PIL import Image
                from rembg import new_session, remove

                if self._rembg_session is None:
                    self._rembg_session = new_session("u2netp")
                pil_in = Image.fromarray(rgb)
                pil_out = remove(pil_in, session=self._rembg_session, only_mask=True)
                return np.asarray(pil_out, dtype=np.float32) / 255.0
            except Exception:
                pass
        return np.zeros(frame_bgr.shape[:2], dtype=np.float32)

    def close(self) -> None:
        self.seg.close()
