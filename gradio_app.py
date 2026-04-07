"""
Gradio-based web interface for Video Translator Pro.
Provides all functionality of the original customtkinter UI.
"""
import os
import tempfile
import gradio as gr
from pathlib import Path
from PIL import Image
import numpy as np

from utils.config import load_config, save_config, LANGUAGES, WHISPER_MODELS, EDGE_TTS_VOICES
from utils.gpu_utils import get_device_info
from utils.ffmpeg_utils import check_ffmpeg, extract_frame, apply_blur_region
from pipeline import TranslationPipeline


class GradioApp:
    def __init__(self):
        self.cfg = load_config()
        self.pipeline = TranslationPipeline(progress_queue=None)
        self._device_info = None
        self.device_info = self._get_device_info_safe()
        
        # State
        self.video_path = None
        self.output_path = None
        self.blur_regions = []
        self.blur_frame_image = None
        self.blur_frame_scale = 1.0
        self.current_srt_content = ""
        self.current_srt_path = None
        
        # Check dependencies
        self.ffmpeg_ok = check_ffmpeg()
    
    def _get_device_info_safe(self):
        """Safely get device info, handling PyTorch import errors."""
        try:
            return get_device_info()
        except Exception:
            return {"name": "CPU", "vram_gb": 0}
        
    def get_device_text(self):
        dev = self.device_info
        text = f"🖥 {dev['name']}"
        if dev.get("vram_gb"):
            text += f" ({dev['vram_gb']}GB VRAM)"
        return text
    
    def get_voices_for_lang(self, lang_name):
        lang_code = LANGUAGES.get(lang_name, "en")
        return EDGE_TTS_VOICES.get(lang_code, ["en-US-JennyNeural"])
    
    def save_settings(self, data):
        """Save settings to config."""
        self.cfg.update(data)
        save_config(self.cfg)
    
    # ── Tab 1: Video Translation ───────────────────────────────────────────
    
    def select_video(self, file_path):
        if file_path is None:
            return "❌ Chưa chọn video", "", gr.update(visible=False)
        
        self.video_path = file_path
        out_dir = str(Path(file_path).parent / "output")
        self.output_path = out_dir
        
        info = f"✅ Video: {Path(file_path).name}\n📁 Output: {out_dir}"
        return info, out_dir, gr.update(visible=True)
    
    def run_extract(self, whisper_model, keep_bg):
        if not self.video_path:
            return "❌ Lỗi: Chưa chọn video!", 0
        
        self.save_settings({
            "whisper_model": whisper_model,
            "keep_background_music": keep_bg,
        })
        
        try:
            from core.extractor import WhisperExtractor, save_srt
            from utils.gpu_utils import get_device
            
            self.pipeline._log("🎙 Bắt đầu trích xuất phụ đề...")
            extractor = WhisperExtractor(
                model_size=whisper_model,
                device=get_device(),
            )
            subs = extractor.transcribe(
                self.video_path,
                progress_cb=lambda p, m: None,  # Simplified for Gradio
            )
            self.pipeline._original_subs = subs
            
            stem = Path(self.video_path).stem
            out_dir = self.output_path or str(Path(self.video_path).parent / "output")
            os.makedirs(out_dir, exist_ok=True)
            srt_path = os.path.join(out_dir, f"{stem}_original.srt")
            save_srt(subs, srt_path)
            
            self.current_srt_content = self._srt_to_text(subs)
            self.current_srt_path = srt_path
            
            msg = f"✅ Trích xuất xong! {len(subs)} đoạn\n📁 {srt_path}"
            return msg, 100
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", 0
    
    def run_translate(self, lang_name, trans_engine, openai_key, gemini_key):
        if not hasattr(self.pipeline, '_original_subs') or not self.pipeline._original_subs:
            return "❌ Lỗi: Chưa có SRT gốc. Hãy chạy bước 1 trước!", 0
        
        self.save_settings({
            "target_language": LANGUAGES.get(lang_name, "vi"),
            "target_language_name": lang_name,
            "translation_engine": trans_engine,
            "openai_api_key": openai_key,
            "gemini_api_key": gemini_key,
        })
        
        try:
            from core.translator import get_translator
            
            api_key = None
            if trans_engine == "openai":
                api_key = openai_key
            elif trans_engine == "gemini":
                api_key = gemini_key
            
            translator = get_translator(trans_engine, api_key)
            target = LANGUAGES.get(lang_name, "vi")
            
            translated = translator.translate_subtitles(
                self.pipeline._original_subs,
                target_lang=target,
                progress_cb=lambda p, m: None,
            )
            self.pipeline._translated_subs = translated
            
            self.current_srt_content = self._srt_to_text(translated)
            
            msg = f"✅ Dịch xong! {len(translated)} đoạn"
            return msg, 100
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", 0
    
    def run_tts_mix(self, tts_engine, tts_voice, tts_threads, burn_subs, 
                    sub_font, sub_size, sub_color, sub_outline, sub_pos, progress=gr.Progress()):
        if not hasattr(self.pipeline, '_translated_subs') or not self.pipeline._translated_subs:
            return "❌ Lỗi: Chưa có SRT dịch. Hãy chạy bước 2 trước!", 0, None
        
        if not self.video_path or not self.output_path:
            return "❌ Lỗi: Chưa chọn video!", 0, None
        
        self.save_settings({
            "tts_engine": tts_engine,
            "edge_tts_voice": tts_voice,
            "tts_threads": tts_threads,
            "burn_subtitles_flag": burn_subs,
            "subtitle_font": sub_font,
            "subtitle_size": sub_size,
            "subtitle_color": sub_color,
            "subtitle_outline_color": sub_outline,
            "subtitle_position": sub_pos,
        })
        
        try:
            from core.tts_engine import EdgeTTSEngine, OmniVoiceEngine, synthesize_subtitles
            from core.audio_processor import build_dubbed_track, mix_audio_tracks, separate_voice_from_music
            from core.extractor import save_srt
            from utils.ffmpeg_utils import get_video_duration, merge_audio_video, hex_to_ass_color, extract_audio
            from utils.gpu_utils import get_device
            
            out_dir = self.output_path
            os.makedirs(out_dir, exist_ok=True)
            stem = Path(self.video_path).stem
            device = get_device()
            
            # Build TTS engine
            if tts_engine == "edge-tts":
                engine = EdgeTTSEngine(voice=tts_voice)
            else:
                engine = OmniVoiceEngine(
                    device=device,
                    ref_audio_path=self.cfg.get("omnivoice_ref_audio"),
                    ref_text=self.cfg.get("omnivoice_ref_text"),
                )
            
            # Synthesize
            tts_dir = os.path.join(out_dir, "tts_segments")
            tts_segments = synthesize_subtitles(
                self.pipeline._translated_subs,
                engine,
                tts_dir,
                max_workers=tts_threads,
            )
            
            # Get duration
            video_duration = get_video_duration(self.video_path)
            
            # Build dubbed track
            temp_dir = os.path.join(out_dir, "_temp")
            os.makedirs(temp_dir, exist_ok=True)
            dubbed_path = os.path.join(temp_dir, "dubbed_track.mp3")
            
            build_dubbed_track(tts_segments, video_duration, dubbed_path, temp_dir)
            
            # Mix with background music
            final_audio = dubbed_path
            if self.cfg.get("keep_background_music", True):
                audio_path = os.path.join(temp_dir, "extracted.wav")
                extract_audio(self.video_path, audio_path)
                sep_dir = os.path.join(temp_dir, "separated")
                _, bg_track = separate_voice_from_music(audio_path, sep_dir, device=device)
                if bg_track:
                    mixed_path = os.path.join(temp_dir, "mixed_audio.mp3")
                    if mix_audio_tracks(dubbed_path, bg_track, mixed_path, bg_volume=self.cfg.get("bg_volume", 0.15)):
                        final_audio = mixed_path
            
            # Merge
            dubbed_video = os.path.join(out_dir, f"{stem}_dubbed.mp4")
            merge_audio_video(self.video_path, final_audio, dubbed_video)
            
            # Save SRT
            srt_out = os.path.join(out_dir, f"{stem}_translated.srt")
            save_srt(self.pipeline._translated_subs, srt_out)
            
            # Burn subtitles
            final_video = None
            if burn_subs:
                final_video = os.path.join(out_dir, f"{stem}_final.mp4")
                primary_color = hex_to_ass_color(sub_color)
                outline_color = hex_to_ass_color(sub_outline)
                from utils.ffmpeg_utils import burn_subtitles
                burn_subtitles(
                    dubbed_video, srt_out, final_video,
                    font_name=sub_font,
                    font_size=sub_size,
                    primary_color=primary_color,
                    outline_color=outline_color,
                    position=sub_pos,
                )
            
            output_file = final_video or dubbed_video
            msg = f"✅ Hoàn thành!\n📁 {output_file}"
            return msg, 100, output_file
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", 0, None
    
    def run_full_pipeline(self, lang_name, whisper_model, trans_engine, tts_engine, 
                         tts_voice, tts_threads, burn_subs, keep_bg,
                         sub_font, sub_size, sub_color, sub_outline, sub_pos,
                         openai_key, gemini_key, progress=gr.Progress()):
        if not self.video_path:
            return "❌ Lỗi: Chưa chọn video!", 0, None
        
        if not self.output_path:
            self.output_path = str(Path(self.video_path).parent / "output")
        
        self.save_settings({
            "target_language": LANGUAGES.get(lang_name, "vi"),
            "target_language_name": lang_name,
            "whisper_model": whisper_model,
            "translation_engine": trans_engine,
            "tts_engine": tts_engine,
            "edge_tts_voice": tts_voice,
            "tts_threads": tts_threads,
            "burn_subtitles_flag": burn_subs,
            "keep_background_music": keep_bg,
            "subtitle_font": sub_font,
            "subtitle_size": sub_size,
            "subtitle_color": sub_color,
            "subtitle_outline_color": sub_outline,
            "subtitle_position": sub_pos,
            "openai_api_key": openai_key,
            "gemini_api_key": gemini_key,
        })
        
        try:
            self.pipeline.run_all(self.video_path, self.output_path, self.cfg)
            
            stem = Path(self.video_path).stem
            output_file = os.path.join(self.output_path, f"{stem}_final.mp4")
            if not os.path.exists(output_file):
                output_file = os.path.join(self.output_path, f"{stem}_dubbed.mp4")
            
            msg = f"✅ Pipeline hoàn thành!\n📁 {output_file}"
            return msg, 100, output_file
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", 0, None
    
    # ── Tab 2: Subtitle Editor ─────────────────────────────────────────────
    
    def load_srt(self, file_path):
        if file_path is None:
            return "❌ Chưa chọn file SRT", ""
        
        try:
            content = Path(file_path).read_text(encoding="utf-8")
            self.current_srt_content = content
            self.current_srt_path = file_path
            return f"✅ Đã tải: {Path(file_path).name}", content
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", ""
    
    def save_srt(self, srt_text, output_path):
        if not srt_text.strip():
            return "❌ Không có nội dung để lưu", output_path
        
        if not output_path:
            output_path = "subtitle.srt"
        
        try:
            Path(output_path).write_text(srt_text, encoding="utf-8")
            return f"✅ Đã lưu: {output_path}", output_path
        except Exception as e:
            return f"❌ Lỗi: {str(e)}", output_path
    
    def _srt_to_text(self, subs):
        """Convert srt.Subtitle list to text format."""
        lines = []
        for sub in subs:
            start = str(sub.start).replace('.', ',')
            end = str(sub.end).replace('.', ',')
            lines.append(f"{sub.index}\n{start} --> {end}\n{sub.content}\n")
        return "\n".join(lines)
    
    # ── Tab 3: Blur Subtitles ──────────────────────────────────────────────
    
    def load_frame_for_blur(self, video_path, blur_intensity):
        if video_path is None:
            return None, "❌ Chưa chọn video", [], self.blur_regions
        
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                frame_path = f.name
            
            ok = extract_frame(video_path, frame_path, time_sec=2.0)
            if not ok:
                return None, "❌ Không thể trích xuất frame", [], self.blur_regions
            
            img = Image.open(frame_path)
            self.blur_frame_image = img
            
            # Resize for display
            max_width = 800
            scale = min(max_width / img.width, 1.0)
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            img_resized = img.resize((new_w, new_h), Image.LANCZOS)
            
            self.blur_frame_scale = scale
            self.blur_frame_orig_size = (img.width, img.height)
            
            return np.array(img_resized), f"✅ Frame loaded ({img.width}x{img.height})", [], self.blur_regions
        except Exception as e:
            return None, f"❌ Lỗi: {str(e)}", [], self.blur_regions
    
    def add_blur_region(self, img, region_text):
        """Add blur region from text input."""
        if not region_text.strip():
            return img, "❌ Nhập tọa độ vùng blur (x y w h)", self.blur_regions
        
        try:
            parts = region_text.strip().split()
            if len(parts) != 4:
                return img, "❌ Format: x y w h", self.blur_regions
            
            x, y, w, h = map(int, parts)
            self.blur_regions.append((x, y, w, h))
            
            # Draw on image
            if img is not None:
                img_with_rect = img.copy()
                import cv2
                cv2.rectangle(img_with_rect, (x, y), (x+w, y+h), (255, 0, 0), 2)
                return img_with_rect, f"✅ Thêm vùng blur #{len(self.blur_regions)}", self.blur_regions
            
            return img, f"✅ Thêm vùng blur #{len(self.blur_regions)}", self.blur_regions
        except Exception as e:
            return img, f"❌ Lỗi: {str(e)}", self.blur_regions
    
    def clear_blur_regions(self, img):
        self.blur_regions.clear()
        return img, "✅ Đã xóa tất cả vùng blur", self.blur_regions
    
    def apply_blur_to_video(self, video_path, blur_intensity, output_path):
        if not video_path:
            return None, "❌ Chưa chọn video"
        
        if not self.blur_regions:
            return None, "❌ Chưa có vùng blur"
        
        if not output_path:
            output_path = str(Path(video_path).parent / "output" / f"{Path(video_path).stem}_blurred.mp4")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        try:
            from utils.ffmpeg_utils import apply_blur_region
            import shutil
            
            current_input = video_path
            tmp = current_input
            
            for i, (x, y, w, h) in enumerate(self.blur_regions):
                tmp_out = str(Path(video_path).parent / "output" / f"_blur_tmp_{i}.mp4")
                ok = apply_blur_region(tmp, tmp_out, x, y, w, h, blur_intensity)
                if ok:
                    if tmp != current_input:
                        try:
                            os.unlink(tmp)
                        except:
                            pass
                    tmp = tmp_out
                else:
                    return None, f"❌ Lỗi blur vùng {i+1}"
            
            shutil.copy2(tmp, output_path)
            if tmp != current_input:
                try:
                    os.unlink(tmp)
                except:
                    pass
            
            self.blur_regions.clear()
            return output_path, f"✅ Blur xong! {len(self.blur_regions)} vùng\n📁 {output_path}"
        except Exception as e:
            return None, f"❌ Lỗi: {str(e)}"
    
    # ── Tab 4: Settings ────────────────────────────────────────────────────
    
    def update_voice_list(self, lang_name):
        voices = self.get_voices_for_lang(lang_name)
        return gr.update(choices=voices, value=voices[0] if voices else None)
    
    def save_all_settings(self, theme, openai_key, gemini_key, ref_audio, ref_text):
        self.save_settings({
            "theme": theme,
            "openai_api_key": openai_key,
            "gemini_api_key": gemini_key,
            "omnivoice_ref_audio": ref_audio,
            "omnivoice_ref_text": ref_text,
        })
        return "✅ Đã lưu cài đặt"


def create_gradio_interface():
    app = GradioApp()
    
    with gr.Blocks(title="🎬 Video Translator Pro") as demo:
        gr.Markdown("# 🎬 Video Translator Pro")
        gr.Markdown(f"**{app.get_device_text()}** | FFmpeg: {'✅' if app.ffmpeg_ok else '❌'}")
        
        with gr.Tabs():
            # ── Tab 1: Video Translation ────────────────────────────────
            with gr.Tab("🎬 Dịch Video"):
                with gr.Row():
                    with gr.Column():
                        video_input = gr.File(label="📹 Video đầu vào", file_types=[".mp4", ".mkv", ".avi", ".mov", ".webm"])
                        output_dir = gr.Textbox(label="📁 Thư mục lưu", placeholder="/path/to/output")
                        video_info = gr.Textbox(label="ℹ️ Thông tin", interactive=False)
                    
                    with gr.Column():
                        lang_dropdown = gr.Dropdown(
                            choices=list(LANGUAGES.keys()),
                            value=app.cfg.get("target_language_name", "Tiếng Việt"),
                            label="🌍 Ngôn ngữ đích"
                        )
                        whisper_model = gr.Dropdown(
                            choices=WHISPER_MODELS,
                            value=app.cfg.get("whisper_model", "base"),
                            label="🎙 Whisper Model"
                        )
                        trans_engine = gr.Dropdown(
                            choices=["google (miễn phí)", "openai", "gemini"],
                            value="google (miễn phí)" if app.cfg.get("translation_engine") == "google" else app.cfg.get("translation_engine", "google (miễn phí)"),
                            label="🔄 Engine dịch"
                        )
                        tts_engine = gr.Dropdown(
                            choices=["edge-tts", "OmniVoice"],
                            value=app.cfg.get("tts_engine", "edge-tts"),
                            label="🔊 TTS Engine"
                        )
                        tts_voice = gr.Dropdown(
                            choices=app.get_voices_for_lang(app.cfg.get("target_language_name", "Tiếng Việt")),
                            value=app.cfg.get("edge_tts_voice", "vi-VN-HoaiMyNeural"),
                            label="🎤 TTS Voice"
                        )
                
                with gr.Accordion("⚙️ Tùy chọn nâng cao", open=False):
                    tts_threads = gr.Slider(1, 8, value=app.cfg.get("tts_threads", 4), step=1, label="TTS Threads")
                    keep_bg = gr.Checkbox(value=app.cfg.get("keep_background_music", True), label="Giữ nhạc nền")
                    burn_subs = gr.Checkbox(value=True, label="Burn phụ đề vào video")
                    sub_font = gr.Textbox(value=app.cfg.get("subtitle_font", "Arial"), label="Font phụ đề")
                    sub_size = gr.Number(value=app.cfg.get("subtitle_size", 24), label="Size phụ đề", precision=0)
                    sub_color = gr.Textbox(value=app.cfg.get("subtitle_color", "#FFFFFF"), label="Màu chữ")
                    sub_outline = gr.Textbox(value=app.cfg.get("subtitle_outline_color", "#000000"), label="Màu viền")
                    sub_pos = gr.Dropdown(["bottom", "top", "center"], value=app.cfg.get("subtitle_position", "bottom"), label="Vị trí")
                
                with gr.Row():
                    btn_extract = gr.Button("1️⃣ Trích xuất SRT", variant="primary")
                    btn_translate = gr.Button("2️⃣ Dịch SRT", variant="success")
                    btn_tts = gr.Button("3️⃣ TTS + Mix Video", variant="warning")
                    btn_all = gr.Button("🚀 Chạy Toàn Bộ", variant="primary")
                
                progress_bar = gr.Slider(0, 100, value=0, label="⏳ Tiến trình", interactive=False)
                status_output = gr.Textbox(label="📊 Trạng thái", interactive=False)
                video_output = gr.File(label="🎥 Video hoàn chỉnh")
                
                # Event handlers
                video_input.change(
                    fn=app.select_video,
                    inputs=[video_input],
                    outputs=[video_info, output_dir, btn_extract]
                )
                
                lang_dropdown.change(
                    fn=app.update_voice_list,
                    inputs=[lang_dropdown],
                    outputs=[tts_voice]
                )
                
                btn_extract.click(
                    fn=app.run_extract,
                    inputs=[whisper_model, keep_bg],
                    outputs=[status_output, progress_bar]
                )
                
                btn_translate.click(
                    fn=app.run_translate,
                    inputs=[lang_dropdown, trans_engine, 
                           gr.Textbox(value=app.cfg.get("openai_api_key", ""), label="OpenAI Key", visible=False),
                           gr.Textbox(value=app.cfg.get("gemini_api_key", ""), label="Gemini Key", visible=False)],
                    outputs=[status_output, progress_bar]
                )
                
                btn_tts.click(
                    fn=app.run_tts_mix,
                    inputs=[tts_engine, tts_voice, tts_threads, burn_subs,
                           sub_font, sub_size, sub_color, sub_outline, sub_pos],
                    outputs=[status_output, progress_bar, video_output]
                )
                
                btn_all.click(
                    fn=app.run_full_pipeline,
                    inputs=[lang_dropdown, whisper_model, trans_engine, tts_engine,
                           tts_voice, tts_threads, burn_subs, keep_bg,
                           sub_font, sub_size, sub_color, sub_outline, sub_pos,
                           gr.Textbox(value=app.cfg.get("openai_api_key", "")),
                           gr.Textbox(value=app.cfg.get("gemini_api_key", ""))],
                    outputs=[status_output, progress_bar, video_output]
                )
            
            # ── Tab 2: Subtitle Editor ──────────────────────────────────
            with gr.Tab("✏️ Phụ Đề"):
                with gr.Row():
                    srt_file_input = gr.File(label="📂 Tải SRT", file_types=[".srt"])
                    srt_file_output = gr.File(label="💾 Lưu SRT")
                
                srt_status = gr.Textbox(label="ℹ️ Trạng thái", interactive=False)
                srt_editor = gr.TextArea(
                    label="📝 Nội dung SRT",
                    lines=20,
                    placeholder="Tải file SRT hoặc chỉnh sửa tại đây..."
                )
                
                srt_load_btn = gr.Button("📂 Đọc file")
                srt_save_btn = gr.Button("💾 Lưu file")
                
                srt_load_btn.click(
                    fn=app.load_srt,
                    inputs=[srt_file_input],
                    outputs=[srt_status, srt_editor]
                )
                
                srt_save_btn.click(
                    fn=app.save_srt,
                    inputs=[srt_editor, srt_file_output],
                    outputs=[srt_status, srt_file_output]
                )
            
            # ── Tab 3: Blur Subtitles ───────────────────────────────────
            with gr.Tab("🎨 Xóa Phụ Đề"):
                with gr.Row():
                    with gr.Column(scale=3):
                        blur_image = gr.Image(label="🖼️ Frame video", type="numpy")
                    with gr.Column(scale=1):
                        blur_intensity = gr.Slider(3, 50, value=15, step=1, label="Cường độ blur")
                        blur_region_input = gr.Textbox(label="Vùng blur (x y w h)", placeholder="100 200 300 50")
                        btn_add_region = gr.Button("➕ Thêm vùng", variant="primary")
                        btn_clear_regions = gr.Button("🗑️ Xóa tất cả", variant="stop")
                        blur_regions_list = gr.Textbox(label="📋 Danh sách vùng", lines=10, interactive=False)
                
                blur_video_input = gr.File(label="📹 Video có phụ đề cần xóa")
                blur_output = gr.File(label="🎥 Video sau khi blur")
                blur_status = gr.Textbox(label="ℹ️ Trạng thái", interactive=False)
                
                btn_load_frame = gr.Button("🖼️ Tải Frame")
                btn_apply_blur = gr.Button("✅ Áp dụng Blur", variant="primary")
                
                btn_load_frame.click(
                    fn=app.load_frame_for_blur,
                    inputs=[blur_video_input, blur_intensity],
                    outputs=[blur_image, blur_status, blur_regions_list, blur_regions_list]
                )
                
                btn_add_region.click(
                    fn=app.add_blur_region,
                    inputs=[blur_image, blur_region_input],
                    outputs=[blur_image, blur_status, blur_regions_list]
                )
                
                btn_clear_regions.click(
                    fn=app.clear_blur_regions,
                    inputs=[blur_image],
                    outputs=[blur_image, blur_status, blur_regions_list]
                )
                
                btn_apply_blur.click(
                    fn=app.apply_blur_to_video,
                    inputs=[blur_video_input, blur_intensity, blur_output],
                    outputs=[blur_output, blur_status]
                )
            
            # ── Tab 4: Settings ─────────────────────────────────────────
            with gr.Tab("⚙️ Cài Đặt"):
                with gr.Row():
                    with gr.Column():
                        theme = gr.Dropdown(["dark", "light", "system"], value=app.cfg.get("theme", "dark"), label="Giao diện")
                        openai_key = gr.Textbox(
                            value=app.cfg.get("openai_api_key", ""),
                            label="🔑 OpenAI API Key",
                            type="password"
                        )
                        gemini_key = gr.Textbox(
                            value=app.cfg.get("gemini_api_key", ""),
                            label="🔑 Gemini API Key",
                            type="password"
                        )
                    
                    with gr.Column():
                        ref_audio = gr.File(label="🎵 Reference Audio (OmniVoice)")
                        ref_text = gr.Textbox(
                            value=app.cfg.get("omnivoice_ref_text", ""),
                            label="📝 Reference Text",
                            lines=3
                        )
                
                btn_save_settings = gr.Button("💾 Lưu Cài Đặt", variant="primary")
                settings_status = gr.Textbox(label="ℹ️ Trạng thái", interactive=False)
                
                btn_save_settings.click(
                    fn=app.save_all_settings,
                    inputs=[theme, openai_key, gemini_key, ref_audio, ref_text],
                    outputs=[settings_status]
                )
    
    return demo


if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())
