"""Translation engines: Google (free), OpenAI, Gemini."""
import logging
import time
from typing import Callable, Optional
import srt

logger = logging.getLogger(__name__)

BATCH_SIZE = 30  # Number of segments per API call


class TranslationEngine:
    """Base class for translation engines."""

    def translate_batch(self, texts: list[str], target_lang: str, source_lang: str = None) -> list[str]:
        raise NotImplementedError

    def translate_subtitles(
        self,
        subtitles: list[srt.Subtitle],
        target_lang: str,
        source_lang: str = None,
        progress_cb: Callable[[float, str], None] = None,
    ) -> list[srt.Subtitle]:
        """Translate all subtitles, returning new list with translated content."""
        translated = []
        total = len(subtitles)

        for batch_start in range(0, total, BATCH_SIZE):
            batch = subtitles[batch_start: batch_start + BATCH_SIZE]
            texts = [s.content for s in batch]

            if progress_cb:
                pct = batch_start / total
                progress_cb(pct, f"Đang dịch {batch_start}/{total}...")

            try:
                translated_texts = self.translate_batch(texts, target_lang, source_lang)
            except Exception as e:
                logger.error(f"Translation batch error: {e}")
                translated_texts = texts  # Fallback: keep original

            for sub, text in zip(batch, translated_texts):
                new_sub = srt.Subtitle(
                    index=sub.index,
                    start=sub.start,
                    end=sub.end,
                    content=text.strip(),
                )
                translated.append(new_sub)

            time.sleep(0.1)  # Rate limit buffer

        if progress_cb:
            progress_cb(1.0, f"Dịch hoàn thành! {total} đoạn")

        return translated


class GoogleFreeTranslator(TranslationEngine):
    """Google Translate via deep-translator (free, no API key)."""

    def translate_batch(self, texts: list[str], target_lang: str, source_lang: str = None) -> list[str]:
        from deep_translator import GoogleTranslator
        # deep-translator handles batches internally via joining
        translator = GoogleTranslator(
            source=source_lang or "auto",
            target=target_lang,
        )
        results = []
        for text in texts:
            if not text.strip():
                results.append(text)
                continue
            try:
                r = translator.translate(text)
                results.append(r or text)
            except Exception as e:
                logger.warning(f"Google translate error: {e}")
                results.append(text)
        return results


class OpenAITranslator(TranslationEngine):
    """OpenAI GPT translation."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.model = model

    def translate_batch(self, texts: list[str], target_lang: str, source_lang: str = None) -> list[str]:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)

        # Send batch as numbered list for efficiency
        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
        src_hint = f" from {source_lang}" if source_lang else ""

        prompt = (
            f"Translate the following subtitle lines{src_hint} to {target_lang}. "
            "Keep the same numbering. Return ONLY the translated lines, one per line, "
            "with number prefix. Preserve tone and natural speech.\n\n"
            f"{numbered}"
        )

        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )

        result_text = response.choices[0].message.content
        return self._parse_numbered(result_text, len(texts), texts)

    @staticmethod
    def _parse_numbered(text: str, expected: int, fallback: list[str]) -> list[str]:
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        results = []
        for line in lines:
            # Remove number prefix like "1. " or "1) "
            import re
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
            if cleaned:
                results.append(cleaned)
        # Pad or trim to expected length
        while len(results) < expected:
            results.append(fallback[len(results)])
        return results[:expected]


class GeminiTranslator(TranslationEngine):
    """Google Gemini translation."""

    def __init__(self, api_key: str, model: str = "gemini-3.1-flash-lite-preview"):
        self.api_key = api_key
        self.model = model

    def translate_batch(self, texts: list[str], target_lang: str, source_lang: str = None) -> list[str]:
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model)

        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
        src_hint = f" từ {source_lang}" if source_lang else ""

        prompt = (
            f"Dịch các dòng phụ đề sau{src_hint} sang {target_lang}. "
            "Giữ nguyên đánh số. Chỉ trả về các dòng đã dịch kèm số thứ tự. "
            "Giữ ngữ điệu tự nhiên như trong phim.\n\n"
            f"{numbered}"
        )

        response = model.generate_content(prompt)
        return OpenAITranslator._parse_numbered(response.text, len(texts), texts)


def get_translator(engine: str, api_key: str = None) -> TranslationEngine:
    """Factory function to get translator by engine name."""
    if engine == "openai":
        if not api_key:
            raise ValueError("OpenAI API key required")
        return OpenAITranslator(api_key)
    elif engine == "gemini":
        if not api_key:
            raise ValueError("Gemini API key required")
        return GeminiTranslator(api_key)
    else:  # google (free)
        return GoogleFreeTranslator()