"""
Audio processing: per-segment timing, concatenation, mixing with background.
Strategy:
  - Each TTS segment is individually speed-adjusted to fit its subtitle window
  - atempo max 2x/min 0.5x (chains for extremes)
  - Then assembled into a full audio track with silence padding
  - Optionally mix with separated background track
"""
import os
import tempfile
import logging
from typing import Callable

from utils.ffmpeg_utils import speed_audio, run_ffmpeg

logger = logging.getLogger(__name__)

# Limits for speed adjustment
MAX_SPEED = 1.8   # Don't go faster than 1.8x (sounds unnatural)
MIN_SPEED = 0.75  # Don't go slower than 0.75x


def adjust_segment_timing(seg_info: dict, temp_dir: str) -> str | None:
    """
    Speed-adjust a single TTS audio segment to fit its subtitle window.
    Returns path to adjusted audio file.
    """
    audio_path = seg_info.get("audio_path")
    if not audio_path or not os.path.exists(audio_path):
        return None

    duration_available = seg_info["end_sec"] - seg_info["start_sec"]
    tts_duration = seg_info["duration"]

    if tts_duration <= 0 or duration_available <= 0:
        return audio_path

    speed_ratio = tts_duration / duration_available

    # Clamp speed ratio
    speed_ratio = max(MIN_SPEED, min(MAX_SPEED, speed_ratio))

    if abs(speed_ratio - 1.0) < 0.02:  # < 2% difference: skip adjustment
        return audio_path

    adjusted_path = os.path.join(temp_dir, f"adj_{os.path.basename(audio_path)}")
    ok = speed_audio(audio_path, adjusted_path, speed_ratio)
    return adjusted_path if ok else audio_path


def build_dubbed_track(
    tts_segments: list[dict],
    video_duration: float,
    output_path: str,
    temp_dir: str,
    progress_cb: Callable[[float, str], None] = None,
) -> bool:
    """
    Build full-length dubbed audio track from TTS segments.
    Uses ffmpeg concat with precise silence padding.
    Returns True on success.
    """
    os.makedirs(temp_dir, exist_ok=True)

    if progress_cb:
        progress_cb(0.0, "Đang căn chỉnh thời gian TTS...")

    # Step 1: Adjust timing for each segment
    adjusted = []
    for i, seg in enumerate(tts_segments):
        adj_path = adjust_segment_timing(seg, temp_dir)
        adjusted.append((seg, adj_path))
        if progress_cb and i % 10 == 0:
            progress_cb(i / len(tts_segments) * 0.4, f"Căn chỉnh {i}/{len(tts_segments)}...")

    if progress_cb:
        progress_cb(0.4, "Đang ghép audio...")

    # Step 2: Build complex filter for ffmpeg
    # We'll create individual segment files with proper silence padding,
    # then concatenate them all.
    segment_files = []
    prev_end = 0.0

    for seg, adj_path in adjusted:
        start = seg["start_sec"]
        end = seg["end_sec"]

        # Insert silence gap before this segment if needed
        gap = start - prev_end
        if gap > 0.05:
            silence_path = os.path.join(temp_dir, f"silence_{start:.3f}.mp3")
            _create_silence(silence_path, gap)
            segment_files.append(silence_path)

        if adj_path and os.path.exists(adj_path):
            segment_files.append(adj_path)

        prev_end = end

    # Trailing silence to match video duration
    trail = video_duration - prev_end
    if trail > 0.1:
        trail_path = os.path.join(temp_dir, "silence_trail.mp3")
        _create_silence(trail_path, trail)
        segment_files.append(trail_path)

    if not segment_files:
        logger.error("No audio segments to assemble")
        return False

    if progress_cb:
        progress_cb(0.7, f"Đang nối {len(segment_files)} đoạn audio...")

    # Step 3: Concat all segments
    return _concat_audio_files(segment_files, output_path)


def _create_silence(output_path: str, duration: float) -> bool:
    """Generate a silent MP3 file of given duration."""
    result = run_ffmpeg([
        "-y", "-f", "lavfi",
        "-i", f"anullsrc=r=44100:cl=stereo",
        "-t", f"{duration:.4f}",
        "-q:a", "9", "-acodec", "libmp3lame",
        output_path
    ], capture=True)
    return result.returncode == 0


def _concat_audio_files(files: list[str], output_path: str) -> bool:
    """Concatenate audio files using ffmpeg concat demuxer."""
    import tempfile as tmpmod
    with tmpmod.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        list_path = f.name
        for file in files:
            # Escape single quotes in path
            escaped = file.replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    result = run_ffmpeg([
        "-y", "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-c:a", "libmp3lame", "-b:a", "192k",
        output_path
    ], capture=True)

    try:
        os.unlink(list_path)
    except Exception:
        pass

    return result.returncode == 0


def separate_voice_from_music(
    audio_path: str,
    output_dir: str,
    model: str = "htdemucs",
    device: str = "cpu",
    progress_cb: Callable[[float, str], None] = None,
) -> tuple[str | None, str | None]:
    """
    Separate vocals and background music using demucs.
    Returns (vocals_path, background_path) or (None, None) on error.
    """
    try:
        import subprocess
        if progress_cb:
            progress_cb(0.0, "Đang tách giọng nói khỏi nhạc nền (demucs)...")

        cmd = [
            "python", "-m", "demucs",
            "--two-stems=vocals",
            "-d", device,
            "-n", model,
            "-o", output_dir,
            audio_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Demucs error: {result.stderr}")
            return None, None

        # Demucs outputs to output_dir/model/stem_name/*.wav
        stem_name = os.path.splitext(os.path.basename(audio_path))[0]
        vocals_path = os.path.join(output_dir, model, stem_name, "vocals.wav")
        no_vocals_path = os.path.join(output_dir, model, stem_name, "no_vocals.wav")

        if progress_cb:
            progress_cb(1.0, "Tách giọng hoàn thành!")

        vocals = vocals_path if os.path.exists(vocals_path) else None
        bg = no_vocals_path if os.path.exists(no_vocals_path) else None
        return vocals, bg

    except Exception as e:
        logger.error(f"Voice separation error: {e}")
        return None, None


def mix_audio_tracks(
    dubbed_track: str,
    background_track: str,
    output_path: str,
    bg_volume: float = 0.15,
) -> bool:
    """Mix dubbed speech with background music."""
    result = run_ffmpeg([
        "-y",
        "-i", dubbed_track,
        "-i", background_track,
        "-filter_complex",
        f"[1:a]volume={bg_volume}[bg];[0:a][bg]amix=inputs=2:duration=first[out]",
        "-map", "[out]",
        "-c:a", "libmp3lame", "-b:a", "192k",
        output_path
    ], capture=True)
    return result.returncode == 0