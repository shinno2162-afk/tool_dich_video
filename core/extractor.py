"""Speech-to-Text extraction using faster-whisper."""
import os
import tempfile
import logging
from pathlib import Path
from typing import Callable, Optional
import srt
from datetime import timedelta

from utils.ffmpeg_utils import extract_audio
from utils.gpu_utils import get_device, get_compute_type

logger = logging.getLogger(__name__)


class WhisperExtractor:
    """Transcribe video/audio to SRT using faster-whisper."""

    def __init__(self, model_size: str = "base", device: str = None):
        self.model_size = model_size
        self.device = device or get_device()
        self.compute_type = get_compute_type(self.device)
        self._model = None

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info(f"Loading Whisper model '{self.model_size}' on {self.device}")
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        video_path: str,
        language: str = None,
        progress_cb: Callable[[float, str], None] = None,
    ) -> list[srt.Subtitle]:
        """
        Transcribe video and return list of srt.Subtitle objects.
        language: ISO code like 'en', 'vi', etc. None = auto-detect.
        """
        # Extract audio to temp WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            if progress_cb:
                progress_cb(0.05, "Đang trích xuất audio...")
            ok = extract_audio(video_path, audio_path)
            if not ok:
                raise RuntimeError("Không thể trích xuất audio từ video")

            if progress_cb:
                progress_cb(0.10, f"Đang tải Whisper model '{self.model_size}'...")
            model = self._load_model()

            if progress_cb:
                progress_cb(0.15, "Đang nhận dạng giọng nói...")

            kwargs = {"beam_size": 5, "word_timestamps": False}
            if language:
                kwargs["language"] = language

            segments, info = model.transcribe(audio_path, **kwargs)

            detected_lang = info.language if not language else language
            logger.info(f"Detected language: {detected_lang}, probability: {info.language_probability:.2f}")

            subtitles = []
            for i, seg in enumerate(segments):
                sub = srt.Subtitle(
                    index=i + 1,
                    start=timedelta(seconds=seg.start),
                    end=timedelta(seconds=seg.end),
                    content=seg.text.strip(),
                )
                subtitles.append(sub)

                if progress_cb and i % 10 == 0:
                    progress_cb(0.15 + 0.55 * (seg.end / (info.duration or 1)),
                                f"Nhận dạng... {i} đoạn")

            if progress_cb:
                progress_cb(0.70, f"Hoàn thành! {len(subtitles)} đoạn")

            return subtitles

        finally:
            try:
                os.unlink(audio_path)
            except Exception:
                pass

    def save_srt(self, subtitles: list[srt.Subtitle], output_path: str) -> None:
        """Save subtitles to SRT file."""
        content = srt.compose(subtitles)
        Path(output_path).write_text(content, encoding="utf-8")


def load_srt(srt_path: str) -> list[srt.Subtitle]:
    """Load SRT file and return list of subtitles."""
    content = Path(srt_path).read_text(encoding="utf-8")
    return list(srt.parse(content))


def save_srt(subtitles: list[srt.Subtitle], output_path: str) -> None:
    """Save subtitles list to SRT file."""
    content = srt.compose(subtitles)
    Path(output_path).write_text(content, encoding="utf-8")