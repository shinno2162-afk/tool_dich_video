"""
Translation pipeline - orchestrates all processing steps.
Runs in worker thread, sends progress to UI via queue.
"""
import os
import logging
import queue
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class TranslationPipeline:
    """
    Stateful pipeline that holds extracted/translated subtitles across steps.
    Thread-safe via progress_queue.
    """

    def __init__(self, progress_queue: queue.Queue):
        self.q = progress_queue
        self._original_subs = None
        self._translated_subs = None
        self._tts_segments = None

    def _progress(self, value: float, msg: str):
        self.q.put(("progress", value, msg))

    def _log(self, msg: str):
        self.q.put(("log", msg))

    def _done(self, msg: str):
        self.q.put(("done", msg))

    def _error(self, msg: str):
        self.q.put(("error", msg))

    # ── Step 1: Extract SRT ───────────────────────────────────────────────────

    def run_extract(self, video_path: str, cfg: dict):
        try:
            from core.extractor import WhisperExtractor, save_srt
            from utils.gpu_utils import get_device

            self._log("🎙 Bắt đầu trích xuất phụ đề...")
            extractor = WhisperExtractor(
                model_size=cfg.get("whisper_model", "base"),
                device=get_device(),
            )
            subs = extractor.transcribe(
                video_path,
                progress_cb=self._progress,
            )
            self._original_subs = subs

            # Auto-save SRT
            stem = Path(video_path).stem
            out_dir = _ensure_output_dir(video_path, cfg)
            srt_path = os.path.join(out_dir, f"{stem}_original.srt")
            save_srt(subs, srt_path)
            self._done(f"Trích xuất xong! {len(subs)} đoạn → {srt_path}")

        except Exception as e:
            logger.exception("Extract error")
            self._error(str(e))

    # ── Step 2: Translate ─────────────────────────────────────────────────────

    def run_translate(self, cfg: dict):
        try:
            if not self._original_subs:
                self._error("Chưa có SRT gốc. Hãy chạy bước 1 trước!")
                return

            from core.translator import get_translator

            engine_name = cfg.get("translation_engine", "google")
            api_key = None
            if engine_name == "openai":
                api_key = cfg.get("openai_api_key", "")
            elif engine_name == "gemini":
                api_key = cfg.get("gemini_api_key", "")

            self._log(f"🌐 Đang dịch với {engine_name}...")
            translator = get_translator(engine_name, api_key)
            target = cfg.get("target_language", "vi")

            self._translated_subs = translator.translate_subtitles(
                self._original_subs,
                target_lang=target,
                progress_cb=self._progress,
            )

            self._done(f"Dịch xong! {len(self._translated_subs)} đoạn")

        except Exception as e:
            logger.exception("Translate error")
            self._error(str(e))

    # ── Step 3: TTS + Mix ─────────────────────────────────────────────────────

    def run_tts_mix(self, video_path: str, output_dir: str, cfg: dict):
        try:
            if not self._translated_subs:
                self._error("Chưa có SRT dịch. Hãy chạy bước 2 trước!")
                return

            self._do_tts_mix(video_path, output_dir, cfg)

        except Exception as e:
            logger.exception("TTS/mix error")
            self._error(str(e))

    def _do_tts_mix(self, video_path: str, output_dir: str, cfg: dict):
        from core.tts_engine import EdgeTTSEngine, OmniVoiceEngine, synthesize_subtitles
        from core.audio_processor import (
            build_dubbed_track, mix_audio_tracks,
            separate_voice_from_music
        )
        from core.extractor import save_srt
        from utils.ffmpeg_utils import (
            get_video_duration, merge_audio_video, burn_subtitles, hex_to_ass_color,
            extract_audio
        )
        from utils.gpu_utils import get_device

        device = get_device()
        out_dir = _ensure_output_dir(video_path, cfg, output_dir)
        stem = Path(video_path).stem

        # Build TTS engine
        tts_engine_name = cfg.get("tts_engine", "edge-tts")
        if tts_engine_name == "edge-tts":
            engine = EdgeTTSEngine(voice=cfg.get("edge_tts_voice", "vi-VN-HoaiMyNeural"))
        else:
            engine = OmniVoiceEngine(
                device=device,
                ref_audio_path=cfg.get("omnivoice_ref_audio"),
                ref_text=cfg.get("omnivoice_ref_text"),
            )

        # Synthesize subtitles
        tts_dir = os.path.join(out_dir, "tts_segments")
        self._log(f"🔊 Đang TTS {len(self._translated_subs)} đoạn...")
        self._progress(0.0, "Đang TTS...")
        tts_segments = synthesize_subtitles(
            self._translated_subs,
            engine,
            tts_dir,
            max_workers=cfg.get("tts_threads", 4),
            progress_cb=self._progress,
        )

        # Get video duration
        video_duration = get_video_duration(video_path)
        self._log(f"⏱ Thời lượng video: {video_duration:.1f}s")

        # Build full dubbed track
        temp_dir = os.path.join(out_dir, "_temp")
        os.makedirs(temp_dir, exist_ok=True)
        dubbed_path = os.path.join(temp_dir, "dubbed_track.mp3")

        self._progress(0.0, "Đang ghép audio theo timeline...")
        ok = build_dubbed_track(
            tts_segments, video_duration, dubbed_path, temp_dir,
            progress_cb=self._progress,
        )
        if not ok:
            self._error("Không thể ghép track audio")
            return

        # Optionally: voice separation + music mixing
        final_audio = dubbed_path
        if cfg.get("keep_background_music", True):
            self._log("🎵 Đang tách nhạc nền...")
            audio_path = os.path.join(temp_dir, "extracted.wav")
            extract_audio(video_path, audio_path)
            sep_dir = os.path.join(temp_dir, "separated")
            _, bg_track = separate_voice_from_music(audio_path, sep_dir, device=device,
                                                     progress_cb=self._progress)
            if bg_track:
                mixed_path = os.path.join(temp_dir, "mixed_audio.mp3")
                mix_ok = mix_audio_tracks(dubbed_path, bg_track, mixed_path,
                                          bg_volume=cfg.get("bg_volume", 0.15))
                if mix_ok:
                    final_audio = mixed_path
                    self._log("✅ Đã mix với nhạc nền")
            else:
                self._log("⚠️ Không tách được nhạc nền (demucs). Dùng track TTS thuần.")

        # Merge dubbed audio into video
        self._progress(0.8, "Đang ghép video + audio...")
        dubbed_video = os.path.join(out_dir, f"{stem}_dubbed.mp4")
        ok = merge_audio_video(video_path, final_audio, dubbed_video)
        if not ok:
            self._error("Không thể ghép audio vào video")
            return

        # Save translated SRT
        srt_out = os.path.join(out_dir, f"{stem}_translated.srt")
        save_srt(self._translated_subs, srt_out)
        self._log(f"📝 SRT dịch: {srt_out}")

        # Optionally burn subtitles
        if cfg.get("burn_subtitles_flag", True):
            self._progress(0.9, "Đang burn phụ đề...")
            final_video = os.path.join(out_dir, f"{stem}_final.mp4")
            primary_color = hex_to_ass_color(cfg.get("subtitle_color", "#FFFFFF"))
            outline_color = hex_to_ass_color(cfg.get("subtitle_outline_color", "#000000"))
            burn_ok = burn_subtitles(
                dubbed_video, srt_out, final_video,
                font_name=cfg.get("subtitle_font", "Arial"),
                font_size=cfg.get("subtitle_size", 24),
                primary_color=primary_color,
                outline_color=outline_color,
                position=cfg.get("subtitle_position", "bottom"),
            )
            if burn_ok:
                self._done(f"✅ Video hoàn chỉnh → {final_video}")
            else:
                self._done(f"Video (không có phụ đề) → {dubbed_video}")
        else:
            self._done(f"Video (không burn phụ đề) → {dubbed_video}")

    # ── Run all steps ─────────────────────────────────────────────────────────

    def run_all(self, video_path: str, output_dir: str, cfg: dict):
        try:
            self._log("🚀 Chạy toàn bộ pipeline...")
            self.run_extract(video_path, cfg)
            if self._original_subs:
                self.run_translate(cfg)
            if self._translated_subs:
                self._do_tts_mix(video_path, output_dir, cfg)
        except Exception as e:
            logger.exception("Full pipeline error")
            self._error(str(e))


def _ensure_output_dir(video_path: str, cfg: dict, explicit_dir: str = None) -> str:
    if explicit_dir:
        out = explicit_dir
    else:
        out = cfg.get("output_dir") or str(Path(video_path).parent / "output")
    os.makedirs(out, exist_ok=True)
    return out