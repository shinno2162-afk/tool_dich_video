"""TTS engines: edge-tts and OmniVoice (HuggingFace k2-fsa/OmniVoice)."""
import asyncio
import os
import tempfile
import logging
import concurrent.futures
from pathlib import Path
from typing import Callable, Optional
import srt

logger = logging.getLogger(__name__)


# ─── Edge TTS ────────────────────────────────────────────────────────────────

class EdgeTTSEngine:
    """Microsoft Edge TTS via edge-tts package."""

    def __init__(self, voice: str = "vi-VN-HoaiMyNeural", rate: str = "+0%", volume: str = "+0%"):
        self.voice = voice
        self.rate = rate
        self.volume = volume

    async def _synthesize_one(self, text: str, output_path: str) -> bool:
        """Async synthesize single text segment."""
        import edge_tts
        try:
            communicate = edge_tts.Communicate(text, self.voice, rate=self.rate, volume=self.volume)
            await communicate.save(output_path)
            return True
        except Exception as e:
            logger.error(f"EdgeTTS error for '{text[:30]}...': {e}")
            return False

    def synthesize_segment(self, text: str, output_path: str) -> bool:
        """Synthesize a single segment (sync wrapper)."""
        return asyncio.run(self._synthesize_one(text, output_path))

    async def _synthesize_batch(self, segments: list[tuple[str, str]]) -> list[bool]:
        """Synthesize multiple segments concurrently."""
        tasks = [self._synthesize_one(text, path) for text, path in segments]
        return await asyncio.gather(*tasks)

    def synthesize_batch(self, segments: list[tuple[str, str]]) -> list[bool]:
        """Synthesize batch of (text, output_path) tuples."""
        return asyncio.run(self._synthesize_batch(segments))

    @staticmethod
    async def list_voices(language: str = None) -> list[dict]:
        import edge_tts
        voices = await edge_tts.list_voices()
        if language:
            voices = [v for v in voices if v["Locale"].lower().startswith(language.lower())]
        return voices


# ─── OmniVoice ───────────────────────────────────────────────────────────────

class OmniVoiceEngine:
    """
    OmniVoice TTS from k2-fsa/OmniVoice.
    Supports voice cloning via reference audio.
    Uses the official omnivoice library.
    """

    def __init__(
        self,
        device: str = None,
        ref_audio_path: str = None,
        ref_text: str = None,
    ):
        from utils.gpu_utils import get_device
        self.device = device or get_device()
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading OmniVoice on {self.device}...")
            try:
                # Use official omnivoice library
                from omnivoice import OmniVoice
                import torch
                
                # Load model based on device
                if self.device == "cuda":
                    self._model = OmniVoice.from_pretrained(
                        "k2-fsa/OmniVoice",
                        device_map="cuda",
                        dtype=torch.float16
                    )
                    logger.info("OmniVoice loaded on GPU (FP16)")
                else:
                    self._model = OmniVoice.from_pretrained(
                        "k2-fsa/OmniVoice",
                        device_map="cpu",
                        dtype=torch.float32
                    )
                    logger.info("OmniVoice loaded on CPU (FP32)")
                    
            except ImportError:
                logger.error("omnivoice package not installed")
                raise RuntimeError(
                    "Không tìm thấy thư viện 'omnivoice'. Hãy cài đặt bằng: "
                    "pip install git+https://github.com/k2-fsa/OmniVoice.git"
                )
            except Exception as e:
                logger.error(f"Failed to load OmniVoice: {e}")
                raise RuntimeError(
                    "Không thể tải OmniVoice. Hãy dùng edge-tts thay thế hoặc "
                    "kiểm tra kết nối internet."
                ) from e
        return self._model

    def synthesize_segment(self, text: str, output_path: str) -> bool:
        """Synthesize text to audio file."""
        try:
            import torch
            import soundfile as sf
            import librosa
            import numpy as np
            
            model = self._load_model()
            
            # Prepare kwargs for voice cloning
            generate_kwargs = {"text": text}
            
            # Add reference audio if provided (voice cloning)
            if self.ref_audio_path and self.ref_text:
                generate_kwargs["prompt_text"] = self.ref_text
                # Load reference audio using librosa (simpler than torchaudio)
                ref_audio, ref_sr = librosa.load(self.ref_audio_path, sr=24000, mono=True)
                # Convert numpy array to torch tensor
                ref_audio_tensor = torch.from_numpy(ref_audio).unsqueeze(0)  # Add batch dimension
                generate_kwargs["prompt_audio"] = ref_audio_tensor
            
            # Generate audio
            audio = model.generate(**generate_kwargs)
            
            # Convert to numpy
            if isinstance(audio, list) and len(audio) > 0:
                audio = audio[0]
            
            # Convert torch tensor to numpy if needed
            if hasattr(audio, 'cpu'):
                audio = audio.cpu()
            if hasattr(audio, 'numpy'):
                audio_np = audio.numpy()
            elif isinstance(audio, np.ndarray):
                audio_np = audio
            else:
                audio_np = np.array(audio)
            
            # Squeeze to 1D if needed
            if audio_np.ndim > 1:
                audio_np = audio_np.squeeze()
            
            # If output path is MP3, save as WAV first then convert
            if output_path.endswith('.mp3'):
                wav_path = output_path.replace('.mp3', '.wav')
                # Save as WAV first using soundfile
                sf.write(wav_path, audio_np, 24000)
                
                # Convert WAV to MP3 using ffmpeg
                from utils.ffmpeg_utils import run_ffmpeg
                import os
                result = run_ffmpeg([
                    "-y", "-i", wav_path,
                    "-codec:a", "libmp3lame", "-q:a", "2",
                    output_path
                ], capture=True)
                
                # Clean up WAV file
                if result.returncode == 0 and os.path.exists(wav_path):
                    os.remove(wav_path)
            else:
                # Save directly as WAV/FLAC using soundfile
                sf.write(output_path, audio_np, 24000)
            
            return True
        except Exception as e:
            logger.error(f"OmniVoice synthesis error: {e}")
            import traceback
            traceback.print_exc()
            return False


# ─── Multi-threaded TTS processor ────────────────────────────────────────────

def get_audio_duration(audio_path: str) -> float:
    """Get audio duration in seconds using pydub."""
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0
    except Exception:
        return 0.0


def synthesize_subtitles(
    subtitles: list[srt.Subtitle],
    engine,  # EdgeTTSEngine or OmniVoiceEngine
    output_dir: str,
    max_workers: int = 4,
    progress_cb: Callable[[float, str], None] = None,
) -> list[dict]:
    """
    Synthesize all subtitle segments with multi-threading.
    Returns list of dicts: {index, start_sec, end_sec, audio_path, duration}
    """
    os.makedirs(output_dir, exist_ok=True)
    total = len(subtitles)
    results = [None] * total

    def process_one(i: int, sub: srt.Subtitle) -> dict:
        audio_path = os.path.join(output_dir, f"seg_{i:04d}.mp3")
        text = sub.content.strip()
        if not text:
            return {
                "index": i,
                "start_sec": sub.start.total_seconds(),
                "end_sec": sub.end.total_seconds(),
                "audio_path": None,
                "duration": 0.0,
                "text": text,
            }

        ok = engine.synthesize_segment(text, audio_path)
        duration = get_audio_duration(audio_path) if ok else 0.0

        return {
            "index": i,
            "start_sec": sub.start.total_seconds(),
            "end_sec": sub.end.total_seconds(),
            "audio_path": audio_path if ok else None,
            "duration": duration,
            "text": text,
        }

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_one, i, sub): i for i, sub in enumerate(subtitles)}
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                sub = subtitles[idx]
                results[idx] = {
                    "index": idx,
                    "start_sec": sub.start.total_seconds(),
                    "end_sec": sub.end.total_seconds(),
                    "audio_path": None,
                    "duration": 0.0,
                    "text": sub.content,
                }
                logger.error(f"TTS segment {idx} error: {e}")
            completed += 1
            if progress_cb:
                progress_cb(completed / total, f"TTS {completed}/{total}...")

    return [r for r in results if r is not None]