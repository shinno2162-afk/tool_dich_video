"""FFmpeg wrapper utilities."""
import os
import subprocess
import shutil
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available in PATH."""
    return shutil.which("ffmpeg") is not None


def get_ffmpeg_path() -> str:
    """Return ffmpeg path, checking bundled copy first."""
    # When bundled with PyInstaller
    import sys
    if getattr(sys, 'frozen', False):
        base = Path(sys._MEIPASS)
        for name in ["ffmpeg.exe", "ffmpeg"]:
            p = base / name
            if p.exists():
                return str(p)
    return "ffmpeg"


def run_ffmpeg(args: list, capture: bool = False) -> subprocess.CompletedProcess:
    """Run ffmpeg with given arguments."""
    cmd = [get_ffmpeg_path()] + args
    logger.debug(f"FFmpeg: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    if result.returncode != 0 and capture:
        logger.error(f"FFmpeg stderr: {result.stderr}")
    return result


def extract_audio(video_path: str, output_path: str, sample_rate: int = 16000) -> bool:
    """Extract audio from video as WAV."""
    result = run_ffmpeg([
        "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1",
        output_path
    ], capture=True)
    return result.returncode == 0


def get_ffprobe_path() -> str:
    """Get ffprobe path, checking bundled copy first."""
    import sys
    if getattr(sys, 'frozen', False):
        base = Path(sys._MEIPASS)
        for name in ["ffprobe.exe", "ffprobe"]:
            p = base / name
            if p.exists():
                return str(p)
    # Try to find ffprobe in PATH
    if shutil.which("ffprobe"):
        return "ffprobe"
    # Fallback: try replacing ffmpeg with ffprobe in path
    ffmpeg_path = get_ffmpeg_path()
    if ffmpeg_path != "ffmpeg":
        ffprobe_path = ffmpeg_path.replace("ffmpeg", "ffprobe").replace(".exe", ".exe" if os.name == "nt" else "")
        if Path(ffprobe_path).exists():
            return ffprobe_path
    return "ffprobe"


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds using ffprobe."""
    ffprobe_path = get_ffprobe_path()
    try:
        result = subprocess.run(
            [ffprobe_path, "-v", "quiet", "-print_format", "json",
             "-show_format", video_path],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace'
        )
        if result.returncode == 0 and result.stdout:
            import json
            data = json.loads(result.stdout)
            if "format" in data and "duration" in data["format"]:
                return float(data["format"]["duration"])
        logger.warning(f"ffprobe failed for {video_path}, trying fallback method")
        # Fallback: use ffmpeg to get duration
        return _get_duration_fallback(video_path)
    except Exception as e:
        logger.error(f"get_video_duration error: {e}")
        return _get_duration_fallback(video_path)


def get_video_info(video_path: str) -> dict:
    """Get video stream info (fps, width, height, duration)."""
    ffprobe_path = get_ffprobe_path()
    info = {"width": 1920, "height": 1080, "fps": 25.0, "duration": 0.0}
    try:
        result = subprocess.run(
            [ffprobe_path, "-v", "quiet", "-print_format", "json",
             "-show_streams", "-show_format", video_path],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace'
        )
        if result.returncode == 0 and result.stdout:
            import json
            data = json.loads(result.stdout)
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "video":
                    info["width"] = stream.get("width", 1920)
                    info["height"] = stream.get("height", 1080)
                    fps_str = stream.get("r_frame_rate", "25/1")
                    try:
                        num, den = fps_str.split("/")
                        info["fps"] = float(num) / float(den)
                    except Exception:
                        info["fps"] = 25.0
            if "format" in data:
                info["duration"] = float(data["format"].get("duration", 0))
    except Exception as e:
        logger.error(f"get_video_info error: {e}")
        # Try fallback for duration
        info["duration"] = _get_duration_fallback(video_path)
    return info


def _get_duration_fallback(video_path: str) -> float:
    """Fallback method to get duration using ffmpeg instead of ffprobe."""
    try:
        result = run_ffmpeg(
            ["-i", video_path],
            capture=True
        )
        # Parse duration from ffmpeg stderr output
        import re
        stderr_text = result.stderr if result.stderr else ""
        match = re.search(r'Duration: (\d{2}):(\d{2}):(\d{2})\.(\d{2})', stderr_text)
        if match:
            hours, minutes, seconds, centiseconds = match.groups()
            total_seconds = (int(hours) * 3600 + 
                           int(minutes) * 60 + 
                           int(seconds) + 
                           int(centiseconds) / 100)
            return total_seconds
    except Exception as e:
        logger.error(f"Fallback duration error: {e}")
    return 0.0


def extract_frame(video_path: str, output_path: str, time_sec: float = 1.0) -> bool:
    """Extract a single frame from video at given time."""
    result = run_ffmpeg([
        "-y", "-ss", str(time_sec), "-i", video_path,
        "-vframes", "1", "-q:v", "2", output_path
    ], capture=True)
    return result.returncode == 0


def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    video_volume: float = 0.0  # 0 = mute original, 1.0 = keep original
) -> bool:
    """Replace audio track in video."""
    if video_volume > 0:
        # Mix original + new audio
        filter_complex = (
            f"[0:a]volume={video_volume}[orig];"
            f"[1:a][orig]amix=inputs=2:duration=first[aout]"
        )
        result = run_ffmpeg([
            "-y", "-i", video_path, "-i", audio_path,
            "-filter_complex", filter_complex,
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            output_path
        ], capture=True)
    else:
        result = run_ffmpeg([
            "-y", "-i", video_path, "-i", audio_path,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", output_path
        ], capture=True)
    return result.returncode == 0


def apply_blur_region(
    video_path: str,
    output_path: str,
    x: int, y: int, w: int, h: int,
    blur_strength: int = 15,
    start_time: float = None,
    end_time: float = None,
) -> bool:
    """Apply blur to a rectangular region (for subtitle removal)."""
    # Build enable expression for time range
    enable = ""
    if start_time is not None and end_time is not None:
        enable = f":enable='between(t,{start_time},{end_time})'"

    # Approach: crop region → blur → overlay back
    filter_complex = (
        f"[0:v]split[main][copy];"
        f"[copy]crop={w}:{h}:{x}:{y},"
        f"boxblur={blur_strength}:{blur_strength}[blurred];"
        f"[main][blurred]overlay={x}:{y}{enable}[out]"
    )
    result = run_ffmpeg([
        "-y", "-i", video_path,
        "-filter_complex", filter_complex,
        "-map", "[out]", "-map", "0:a?",
        "-c:a", "copy",
        output_path
    ], capture=True)
    return result.returncode == 0


def burn_subtitles(
    video_path: str,
    srt_path: str,
    output_path: str,
    font_name: str = "Arial",
    font_size: int = 24,
    primary_color: str = "&H00FFFFFF",   # ASS color format (BBGGRR)
    outline_color: str = "&H00000000",
    shadow: int = 1,
    position: str = "bottom",           # bottom / top / center
) -> bool:
    """Burn SRT subtitles into video using ffmpeg subtitles filter."""
    # Build ASS style override
    marginv = 30 if position == "bottom" else 10
    alignment = 2 if position == "bottom" else (8 if position == "top" else 5)

    force_style = (
        f"FontName={font_name},"
        f"FontSize={font_size},"
        f"PrimaryColour={primary_color},"
        f"OutlineColour={outline_color},"
        f"Outline=2,Shadow={shadow},"
        f"Alignment={alignment},"
        f"MarginV={marginv}"
    )
    result = run_ffmpeg([
        "-y", "-i", video_path,
        "-vf", f"subtitles='{srt_path}':force_style='{force_style}'",
        "-c:a", "copy",
        output_path
    ], capture=True)
    return result.returncode == 0


def hex_to_ass_color(hex_color: str) -> str:
    """Convert #RRGGBB to ASS &H00BBGGRR format."""
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}"


def speed_audio(input_path: str, output_path: str, speed: float) -> bool:
    """Change audio speed using atempo filter (chains for extreme values)."""
    # atempo supports 0.5 to 2.0; chain filters for values outside range
    filters = []
    remaining = speed
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.4f}")
    filter_str = ",".join(filters)

    result = run_ffmpeg([
        "-y", "-i", input_path,
        "-filter:a", filter_str,
        output_path
    ], capture=True)
    return result.returncode == 0