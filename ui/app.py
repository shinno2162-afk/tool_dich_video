"""
Main application window.
Tab layout:
  1. 🎬 Dịch Video   - main workflow
  2. ✏️ Phụ Đề       - subtitle editor
  3. 🎨 Xóa Phụ Đề  - blur region selector
  4. ⚙️ Cài Đặt      - API keys, preferences
"""
import os
import sys
import threading
import logging
import queue
from pathlib import Path
import customtkinter as ctk
from tkinter import filedialog, messagebox

from utils.config import load_config, save_config, LANGUAGES, WHISPER_MODELS
from utils.gpu_utils import get_device_info
from utils.ffmpeg_utils import check_ffmpeg

logger = logging.getLogger(__name__)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🎬 Video Translator Pro")
        self.geometry("1100x750")
        self.minsize(900, 650)

        # App state
        self.cfg = load_config()
        self.progress_queue = queue.Queue()
        self.current_project = None
        self.video_path = ctk.StringVar()
        self.output_path = ctk.StringVar()
        self._worker_thread = None

        # Device info
        self.device_info = get_device_info()

        ctk.set_appearance_mode(self.cfg.get("theme", "dark"))
        ctk.set_default_color_theme("blue")

        self._build_ui()
        self._check_dependencies()
        self.after(100, self._poll_progress)

    # ── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Top bar
        top = ctk.CTkFrame(self, height=50, corner_radius=0)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(top, text="🎬 Video Translator Pro",
                     font=ctk.CTkFont(size=18, weight="bold")).grid(row=0, column=0, padx=15, pady=10)

        # Device badge
        dev = self.device_info
        dev_text = f"🖥 {dev['name']}"
        if dev.get("vram_gb"):
            dev_text += f" ({dev['vram_gb']}GB VRAM)"
        ctk.CTkLabel(top, text=dev_text, font=ctk.CTkFont(size=11),
                     text_color="gray70").grid(row=0, column=2, padx=15, pady=10)

        # Tab view
        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)

        for name in ["🎬 Dịch Video", "✏️ Phụ Đề", "🎨 Xóa Phụ Đề", "⚙️ Cài Đặt"]:
            self.tabs.add(name)

        self._build_translate_tab()
        self._build_subtitle_tab()
        self._build_blur_tab()
        self._build_settings_tab()

    # ── Tab 1: Dịch Video ────────────────────────────────────────────────────

    def _build_translate_tab(self):
        tab = self.tabs.tab("🎬 Dịch Video")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(4, weight=1)

        # ── File selection ─────────────────────────────
        file_frame = ctk.CTkFrame(tab)
        file_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        file_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(file_frame, text="Video đầu vào:").grid(row=0, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkEntry(file_frame, textvariable=self.video_path, placeholder_text="Chọn file video...").grid(
            row=0, column=1, padx=5, pady=8, sticky="ew")
        ctk.CTkButton(file_frame, text="📂", width=40,
                      command=self._browse_video).grid(row=0, column=2, padx=(0, 5), pady=8)

        ctk.CTkLabel(file_frame, text="Lưu vào:").grid(row=1, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkEntry(file_frame, textvariable=self.output_path, placeholder_text="Thư mục xuất file...").grid(
            row=1, column=1, padx=5, pady=8, sticky="ew")
        ctk.CTkButton(file_frame, text="📂", width=40,
                      command=self._browse_output).grid(row=1, column=2, padx=(0, 5), pady=8)

        # ── Options ────────────────────────────────────
        opt_frame = ctk.CTkFrame(tab)
        opt_frame.grid(row=1, column=0, sticky="ew", padx=5, pady=5)
        for i in range(6):
            opt_frame.grid_columnconfigure(i * 2 + 1, weight=1)

        # Row 0 of options
        opts_r0 = [
            ("Ngôn ngữ đích:", "_lang_var", list(LANGUAGES.keys()), self.cfg.get("target_language_name", "Tiếng Việt")),
            ("Whisper Model:", "_whisper_var", WHISPER_MODELS, self.cfg.get("whisper_model", "base")),
            ("Bản dịch:", "_trans_var", ["google (miễn phí)", "openai", "gemini"], self._trans_engine_display()),
        ]
        for col, (label, attr, vals, default) in enumerate(opts_r0):
            ctk.CTkLabel(opt_frame, text=label).grid(row=0, column=col * 2, padx=(10, 2), pady=8, sticky="w")
            var = ctk.StringVar(value=default)
            setattr(self, attr, var)
            cb = ctk.CTkComboBox(opt_frame, values=vals, variable=var, width=180)
            cb.grid(row=0, column=col * 2 + 1, padx=(0, 10), pady=8, sticky="ew")

        # Row 1 of options
        ctk.CTkLabel(opt_frame, text="TTS Engine:").grid(row=1, column=0, padx=(10, 2), pady=8, sticky="w")
        self._tts_engine_var = ctk.StringVar(value=self.cfg.get("tts_engine", "edge-tts"))
        tts_cb = ctk.CTkComboBox(opt_frame, values=["edge-tts", "OmniVoice"],
                                  variable=self._tts_engine_var, width=180,
                                  command=self._on_tts_engine_change)
        tts_cb.grid(row=1, column=1, padx=(0, 10), pady=8, sticky="ew")

        ctk.CTkLabel(opt_frame, text="TTS Voice:").grid(row=1, column=2, padx=(10, 2), pady=8, sticky="w")
        self._voice_var = ctk.StringVar(value=self.cfg.get("edge_tts_voice", "vi-VN-HoaiMyNeural"))
        self._voice_cb = ctk.CTkComboBox(opt_frame, values=self._get_voices_for_lang(),
                                          variable=self._voice_var, width=220)
        self._voice_cb.grid(row=1, column=3, padx=(0, 10), pady=8, sticky="ew")
        self._lang_var.trace_add("write", lambda *_: self._update_voice_list())

        ctk.CTkLabel(opt_frame, text="TTS Threads:").grid(row=1, column=4, padx=(10, 2), pady=8, sticky="w")
        self._threads_var = ctk.IntVar(value=self.cfg.get("tts_threads", 4))
        ctk.CTkSlider(opt_frame, from_=1, to=8, number_of_steps=7,
                      variable=self._threads_var).grid(row=1, column=5, padx=(0, 10), pady=8, sticky="ew")

        # Row 2 options (checkboxes)
        self._keep_bg_var = ctk.BooleanVar(value=self.cfg.get("keep_background_music", True))
        self._burn_subs_var = ctk.BooleanVar(value=True)
        self._add_trans_subs_var = ctk.BooleanVar(value=True)

        ctk.CTkCheckBox(opt_frame, text="Giữ nhạc nền", variable=self._keep_bg_var).grid(
            row=2, column=0, columnspan=2, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(opt_frame, text="Burn phụ đề vào video", variable=self._burn_subs_var).grid(
            row=2, column=2, columnspan=2, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(opt_frame, text="Thêm phụ đề dịch", variable=self._add_trans_subs_var).grid(
            row=2, column=4, columnspan=2, padx=10, pady=6, sticky="w")

        # ── Action buttons ─────────────────────────────
        btn_frame = ctk.CTkFrame(tab, fg_color="transparent")
        btn_frame.grid(row=2, column=0, sticky="ew", padx=5, pady=5)

        btn_configs = [
            ("1️⃣ Trích xuất SRT", "blue", self._run_extract),
            ("2️⃣ Dịch SRT", "green", self._run_translate),
            ("3️⃣ TTS + Mix Video", "orange", self._run_tts_and_mix),
            ("🚀 Chạy Toàn Bộ", "#8B5CF6", self._run_all),
        ]
        for i, (text, color, cmd) in enumerate(btn_configs):
            b = ctk.CTkButton(btn_frame, text=text, command=cmd,
                               fg_color=color if color.startswith("#") else None)
            b.grid(row=0, column=i, padx=6, pady=8, sticky="ew")
            btn_frame.grid_columnconfigure(i, weight=1)

        # ── Progress ───────────────────────────────────
        prog_frame = ctk.CTkFrame(tab)
        prog_frame.grid(row=3, column=0, sticky="ew", padx=5, pady=5)
        prog_frame.grid_columnconfigure(0, weight=1)

        self._progress_bar = ctk.CTkProgressBar(prog_frame)
        self._progress_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        self._progress_bar.set(0)

        self._status_label = ctk.CTkLabel(prog_frame, text="Sẵn sàng",
                                           font=ctk.CTkFont(size=12), text_color="gray70")
        self._status_label.grid(row=1, column=0, padx=10, pady=(0, 8))

        # ── Log ────────────────────────────────────────
        self._log_box = ctk.CTkTextbox(tab, height=140, font=ctk.CTkFont(family="Consolas", size=11))
        self._log_box.grid(row=4, column=0, sticky="nsew", padx=5, pady=(0, 5))

    # ── Tab 2: Phụ Đề Editor ─────────────────────────────────────────────────

    def _build_subtitle_tab(self):
        tab = self.tabs.tab("✏️ Phụ Đề")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        # Toolbar
        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        ctk.CTkButton(toolbar, text="📂 Tải SRT", width=110, command=self._load_srt_file).grid(
            row=0, column=0, padx=5)
        ctk.CTkButton(toolbar, text="💾 Lưu SRT", width=110, command=self._save_srt_file).grid(
            row=0, column=1, padx=5)

        # Style options
        ctk.CTkLabel(toolbar, text="Font:").grid(row=0, column=2, padx=(20, 2))
        self._sub_font_var = ctk.StringVar(value=self.cfg.get("subtitle_font", "Arial"))
        ctk.CTkEntry(toolbar, textvariable=self._sub_font_var, width=100).grid(row=0, column=3, padx=2)

        ctk.CTkLabel(toolbar, text="Size:").grid(row=0, column=4, padx=(10, 2))
        self._sub_size_var = ctk.IntVar(value=self.cfg.get("subtitle_size", 24))
        ctk.CTkEntry(toolbar, textvariable=self._sub_size_var, width=50).grid(row=0, column=5, padx=2)

        ctk.CTkLabel(toolbar, text="Màu chữ:").grid(row=0, column=6, padx=(10, 2))
        self._sub_color_var = ctk.StringVar(value=self.cfg.get("subtitle_color", "#FFFFFF"))
        ctk.CTkEntry(toolbar, textvariable=self._sub_color_var, width=80).grid(row=0, column=7, padx=2)

        ctk.CTkLabel(toolbar, text="Viền:").grid(row=0, column=8, padx=(10, 2))
        self._sub_outline_var = ctk.StringVar(value=self.cfg.get("subtitle_outline_color", "#000000"))
        ctk.CTkEntry(toolbar, textvariable=self._sub_outline_var, width=80).grid(row=0, column=9, padx=2)

        ctk.CTkLabel(toolbar, text="Vị trí:").grid(row=0, column=10, padx=(10, 2))
        self._sub_pos_var = ctk.StringVar(value=self.cfg.get("subtitle_position", "bottom"))
        ctk.CTkComboBox(toolbar, values=["bottom", "top", "center"],
                         variable=self._sub_pos_var, width=90).grid(row=0, column=11, padx=2)

        # Subtitle text editor
        self._srt_editor = ctk.CTkTextbox(tab, font=ctk.CTkFont(family="Consolas", size=12))
        self._srt_editor.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self._srt_editor.insert("end", "# Tải file SRT hoặc trích xuất từ video để chỉnh sửa...\n")

    # ── Tab 3: Xóa Phụ Đề (Blur) ─────────────────────────────────────────────

    def _build_blur_tab(self):
        tab = self.tabs.tab("🎨 Xóa Phụ Đề")
        tab.grid_columnconfigure(0, weight=3)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        # Toolbar
        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=5, pady=5)

        ctk.CTkButton(toolbar, text="🖼 Load Frame", command=self._load_blur_frame).grid(
            row=0, column=0, padx=5)
        ctk.CTkLabel(toolbar, text="Cường độ blur:").grid(row=0, column=1, padx=(20, 5))
        self._blur_strength_var = ctk.IntVar(value=15)
        ctk.CTkSlider(toolbar, from_=3, to=50, variable=self._blur_strength_var, width=150).grid(
            row=0, column=2, padx=5)
        ctk.CTkButton(toolbar, text="➕ Thêm vùng", command=self._add_blur_region, fg_color="green").grid(
            row=0, column=3, padx=5)
        ctk.CTkButton(toolbar, text="🗑 Xóa tất cả", command=self._clear_blur_regions, fg_color="red").grid(
            row=0, column=4, padx=5)
        ctk.CTkButton(toolbar, text="✅ Áp dụng Blur", command=self._apply_blur).grid(
            row=0, column=5, padx=5)

        # Canvas for frame preview
        self._blur_canvas_frame = ctk.CTkFrame(tab)
        self._blur_canvas_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        import tkinter as tk
        self._blur_canvas = tk.Canvas(self._blur_canvas_frame, bg="#1a1a2e", cursor="crosshair")
        self._blur_canvas.pack(fill="both", expand=True)
        self._blur_canvas.bind("<ButtonPress-1>", self._blur_canvas_mouse_down)
        self._blur_canvas.bind("<B1-Motion>", self._blur_canvas_mouse_drag)
        self._blur_canvas.bind("<ButtonRelease-1>", self._blur_canvas_mouse_up)

        # Blur rect state
        self._blur_rect_start = None
        self._blur_rect_current = None
        self._blur_regions = []  # list of (x1,y1,x2,y2) in canvas coords
        self._blur_frame_image = None
        self._blur_frame_scale = 1.0

        # Right panel: region list
        right = ctk.CTkFrame(tab)
        right.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        right.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(right, text="Vùng Blur", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=8)
        self._blur_regions_box = ctk.CTkTextbox(right, width=180)
        self._blur_regions_box.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

    # ── Tab 4: Cài Đặt ───────────────────────────────────────────────────────

    def _build_settings_tab(self):
        tab = self.tabs.tab("⚙️ Cài Đặt")
        tab.grid_columnconfigure(1, weight=1)

        row = 0

        def add_row(label, var, placeholder="", is_password=False):
            nonlocal row
            ctk.CTkLabel(tab, text=label).grid(row=row, column=0, padx=15, pady=8, sticky="w")
            entry = ctk.CTkEntry(tab, textvariable=var, placeholder_text=placeholder,
                                  show="*" if is_password else "")
            entry.grid(row=row, column=1, padx=(0, 15), pady=8, sticky="ew")
            row += 1

        self._openai_key_var = ctk.StringVar(value=self.cfg.get("openai_api_key", ""))
        self._gemini_key_var = ctk.StringVar(value=self.cfg.get("gemini_api_key", ""))

        add_row("OpenAI API Key:", self._openai_key_var, "sk-...", is_password=True)
        add_row("Gemini API Key:", self._gemini_key_var, "AIza...", is_password=True)

        # OmniVoice section
        ctk.CTkLabel(tab, text="── OmniVoice Clone Voice ──",
                     font=ctk.CTkFont(weight="bold")).grid(row=row, column=0, columnspan=2, padx=15, pady=(15, 5))
        row += 1

        ctk.CTkLabel(tab, text="Reference Audio (5-10s):").grid(row=row, column=0, padx=15, pady=8, sticky="w")
        ref_frame = ctk.CTkFrame(tab, fg_color="transparent")
        ref_frame.grid(row=row, column=1, sticky="ew", padx=(0, 15))
        ref_frame.grid_columnconfigure(0, weight=1)
        self._ref_audio_var = ctk.StringVar(value=self.cfg.get("omnivoice_ref_audio", ""))
        ctk.CTkEntry(ref_frame, textvariable=self._ref_audio_var).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(ref_frame, text="📂", width=40,
                      command=self._browse_ref_audio).grid(row=0, column=1, padx=(5, 0))
        row += 1

        ctk.CTkLabel(tab, text="Reference Text:").grid(row=row, column=0, padx=15, pady=8, sticky="w")
        self._ref_text_var = ctk.StringVar(value=self.cfg.get("omnivoice_ref_text", ""))
        ctk.CTkEntry(tab, textvariable=self._ref_text_var,
                     placeholder_text="Nội dung audio tham chiếu...").grid(
            row=row, column=1, padx=(0, 15), pady=8, sticky="ew")
        row += 1

        # Theme
        ctk.CTkLabel(tab, text="Giao diện:").grid(row=row, column=0, padx=15, pady=8, sticky="w")
        self._theme_var = ctk.StringVar(value=self.cfg.get("theme", "dark"))
        ctk.CTkComboBox(tab, values=["dark", "light", "system"], variable=self._theme_var,
                         command=lambda v: ctk.set_appearance_mode(v)).grid(
            row=row, column=1, padx=(0, 15), pady=8, sticky="w")
        row += 1

        # Save button
        ctk.CTkButton(tab, text="💾 Lưu Cài Đặt", command=self._save_settings).grid(
            row=row, column=0, columnspan=2, padx=15, pady=20)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _trans_engine_display(self):
        e = self.cfg.get("translation_engine", "google")
        if e == "google":
            return "google (miễn phí)"
        return e

    def _get_trans_engine(self) -> str:
        v = self._trans_var.get()
        if "google" in v:
            return "google"
        return v

    def _get_voices_for_lang(self) -> list[str]:
        from utils.config import EDGE_TTS_VOICES
        lang_name = self._lang_var.get() if hasattr(self, '_lang_var') else self.cfg.get("target_language_name", "Tiếng Việt")
        from utils.config import LANGUAGES
        lang_code = LANGUAGES.get(lang_name, "en")
        return EDGE_TTS_VOICES.get(lang_code, ["en-US-JennyNeural"])

    def _update_voice_list(self):
        voices = self._get_voices_for_lang()
        self._voice_cb.configure(values=voices)
        if voices:
            self._voice_var.set(voices[0])

    def _on_tts_engine_change(self, val):
        is_edge = val == "edge-tts"
        self._voice_cb.configure(state="normal" if is_edge else "disabled")

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Chọn video",
            filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm *.flv"), ("All", "*.*")]
        )
        if path:
            self.video_path.set(path)
            out_dir = str(Path(path).parent / "output")
            self.output_path.set(out_dir)
            self._log(f"📁 Video: {path}")

    def _browse_output(self):
        path = filedialog.askdirectory(title="Chọn thư mục lưu")
        if path:
            self.output_path.set(path)

    def _browse_ref_audio(self):
        path = filedialog.askopenfilename(
            title="Chọn audio tham chiếu",
            filetypes=[("Audio", "*.mp3 *.wav *.m4a *.flac"), ("All", "*.*")]
        )
        if path:
            self._ref_audio_var.set(path)

    def _load_srt_file(self):
        path = filedialog.askopenfilename(filetypes=[("SRT", "*.srt"), ("All", "*.*")])
        if path:
            content = Path(path).read_text(encoding="utf-8")
            self._srt_editor.delete("1.0", "end")
            self._srt_editor.insert("end", content)

    def _save_srt_file(self):
        path = filedialog.asksaveasfilename(defaultextension=".srt",
                                              filetypes=[("SRT", "*.srt")])
        if path:
            content = self._srt_editor.get("1.0", "end")
            Path(path).write_text(content, encoding="utf-8")
            self._log(f"✅ Đã lưu SRT: {path}")

    def _save_settings(self):
        from utils.config import LANGUAGES
        lang_name = self._lang_var.get()
        self.cfg.update({
            "openai_api_key": self._openai_key_var.get(),
            "gemini_api_key": self._gemini_key_var.get(),
            "target_language": LANGUAGES.get(lang_name, "vi"),
            "target_language_name": lang_name,
            "whisper_model": self._whisper_var.get(),
            "translation_engine": self._get_trans_engine(),
            "tts_engine": self._tts_engine_var.get(),
            "edge_tts_voice": self._voice_var.get(),
            "tts_threads": self._threads_var.get(),
            "keep_background_music": self._keep_bg_var.get(),
            "subtitle_font": self._sub_font_var.get(),
            "subtitle_size": int(self._sub_size_var.get()),
            "subtitle_color": self._sub_color_var.get(),
            "subtitle_outline_color": self._sub_outline_var.get(),
            "subtitle_position": self._sub_pos_var.get(),
            "omnivoice_ref_audio": self._ref_audio_var.get(),
            "omnivoice_ref_text": self._ref_text_var.get(),
            "theme": self._theme_var.get(),
        })
        save_config(self.cfg)
        self._log("✅ Đã lưu cài đặt")

    def _log(self, msg: str):
        self._log_box.insert("end", msg + "\n")
        self._log_box.see("end")

    def _set_progress(self, value: float, status: str):
        self._progress_bar.set(value)
        self._status_label.configure(text=status)

    def _poll_progress(self):
        """Poll the progress queue and update UI."""
        try:
            while True:
                item = self.progress_queue.get_nowait()
                if isinstance(item, tuple):
                    if item[0] == "progress":
                        self._set_progress(item[1], item[2])
                    elif item[0] == "log":
                        self._log(item[1])
                    elif item[0] == "done":
                        self._set_progress(1.0, "✅ Hoàn thành!")
                        self._log(f"✅ {item[1]}")
                    elif item[0] == "error":
                        self._set_progress(0, f"❌ Lỗi")
                        self._log(f"❌ Lỗi: {item[1]}")
                        messagebox.showerror("Lỗi", str(item[1]))
        except Exception:
            pass
        self.after(100, self._poll_progress)

    def _check_dependencies(self):
        if not check_ffmpeg():
            self._log("⚠️ FFmpeg không tìm thấy! Hãy cài đặt ffmpeg và thêm vào PATH.")
        else:
            self._log("✅ FFmpeg OK")
        dev = self.device_info
        self._log(f"🖥 Device: {dev['name']}" + (f" | VRAM: {dev['vram_gb']}GB" if dev.get("vram_gb") else ""))

    def _is_busy(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _run_in_thread(self, func):
        if self._is_busy():
            messagebox.showwarning("Đang chạy", "Đang có tác vụ đang chạy. Vui lòng chờ...")
            return
        self._worker_thread = threading.Thread(target=func, daemon=True)
        self._worker_thread.start()

    def _get_pipeline(self):
        """Return shared pipeline instance, initializing if needed."""
        from pipeline import TranslationPipeline
        if not hasattr(self, '_pipeline') or self._pipeline is None:
            self._pipeline = TranslationPipeline(self.progress_queue)
        return self._pipeline

    def _run_extract(self):
        if not self.video_path.get():
            messagebox.showwarning("Thiếu file", "Chọn file video trước!")
            return
        self._save_settings()
        self._run_in_thread(lambda: self._get_pipeline().run_extract(
            self.video_path.get(), self.cfg
        ))

    def _run_translate(self):
        if not self.video_path.get():
            messagebox.showwarning("Thiếu file", "Chọn file video trước!")
            return
        self._save_settings()
        self._run_in_thread(lambda: self._get_pipeline().run_translate(self.cfg))

    def _run_tts_and_mix(self):
        if not self.video_path.get():
            messagebox.showwarning("Thiếu file", "Chọn file video trước!")
            return
        self._save_settings()
        self._run_in_thread(lambda: self._get_pipeline().run_tts_mix(
            self.video_path.get(), self.output_path.get(), self.cfg
        ))

    def _run_all(self):
        if not self.video_path.get():
            messagebox.showwarning("Thiếu file", "Chọn file video trước!")
            return
        self._save_settings()
        self._run_in_thread(lambda: self._get_pipeline().run_all(
            self.video_path.get(), self.output_path.get(), self.cfg
        ))

    # ── Blur tab handlers ─────────────────────────────────────────────────────

    def _load_blur_frame(self):
        path = self.video_path.get()
        if not path:
            path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov")])
        if not path:
            return
        import tempfile
        from utils.ffmpeg_utils import extract_frame
        from PIL import Image, ImageTk
        import tkinter as tk

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            frame_path = f.name

        ok = extract_frame(path, frame_path, time_sec=2.0)
        if not ok:
            self._log("❌ Không thể trích xuất frame")
            return

        img = Image.open(frame_path)
        canvas_w = self._blur_canvas.winfo_width() or 640
        canvas_h = self._blur_canvas.winfo_height() or 360
        scale = min(canvas_w / img.width, canvas_h / img.height, 1.0)
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        self._blur_frame_scale = scale
        self._blur_frame_orig_size = (img.width, img.height)
        self._blur_photo = ImageTk.PhotoImage(img_resized)
        self._blur_canvas.delete("all")
        self._blur_canvas.create_image(0, 0, anchor="nw", image=self._blur_photo)
        self._log("🖼 Đã tải frame. Kéo chuột để chọn vùng blur.")

    def _blur_canvas_mouse_down(self, event):
        self._blur_rect_start = (event.x, event.y)
        self._blur_rect_current = self._blur_canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#FF4444", width=2, dash=(4, 4)
        )

    def _blur_canvas_mouse_drag(self, event):
        if self._blur_rect_current and self._blur_rect_start:
            x0, y0 = self._blur_rect_start
            self._blur_canvas.coords(self._blur_rect_current, x0, y0, event.x, event.y)

    def _blur_canvas_mouse_up(self, event):
        if self._blur_rect_start:
            x0, y0 = self._blur_rect_start
            x1, y1 = event.x, event.y
            if abs(x1 - x0) > 10 and abs(y1 - y0) > 10:
                self._blur_regions.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
                self._update_blur_regions_display()
            self._blur_rect_start = None
            self._blur_rect_current = None

    def _add_blur_region(self):
        self._log("🔲 Kéo chuột trên frame để chọn vùng blur")

    def _clear_blur_regions(self):
        self._blur_regions.clear()
        self._blur_canvas.delete("rect")
        self._update_blur_regions_display()

    def _update_blur_regions_display(self):
        self._blur_regions_box.delete("1.0", "end")
        scale = getattr(self, "_blur_frame_scale", 1.0)
        for i, (x0, y0, x1, y1) in enumerate(self._blur_regions):
            # Convert canvas coords to actual video coords
            rx = int(x0 / scale)
            ry = int(y0 / scale)
            rw = int((x1 - x0) / scale)
            rh = int((y1 - y0) / scale)
            self._blur_regions_box.insert("end", f"Vùng {i+1}: x={rx} y={ry} w={rw} h={rh}\n")

    def _apply_blur(self):
        if not self.video_path.get():
            messagebox.showwarning("Thiếu", "Chọn file video trước!")
            return
        if not self._blur_regions:
            messagebox.showwarning("Thiếu", "Chọn ít nhất 1 vùng blur!")
            return

        out_dir = self.output_path.get() or str(Path(self.video_path.get()).parent / "output")
        os.makedirs(out_dir, exist_ok=True)
        stem = Path(self.video_path.get()).stem
        out_path = os.path.join(out_dir, f"{stem}_blurred.mp4")
        strength = self._blur_strength_var.get()
        scale = getattr(self, "_blur_frame_scale", 1.0)

        def do_blur():
            from utils.ffmpeg_utils import apply_blur_region
            import shutil
            current_input = self.video_path.get()
            tmp = current_input

            for i, (x0, y0, x1, y1) in enumerate(self._blur_regions):
                rx = int(x0 / scale)
                ry = int(y0 / scale)
                rw = int((x1 - x0) / scale)
                rh = int((y1 - y0) / scale)

                self.progress_queue.put(("progress", (i + 1) / len(self._blur_regions),
                                          f"Blur vùng {i+1}/{len(self._blur_regions)}..."))
                tmp_out = os.path.join(out_dir, f"_blur_tmp_{i}.mp4")
                ok = apply_blur_region(tmp, tmp_out, rx, ry, rw, rh, strength)
                if ok:
                    if tmp != current_input:
                        try: os.unlink(tmp)
                        except: pass
                    tmp = tmp_out
                else:
                    self.progress_queue.put(("error", f"Lỗi blur vùng {i+1}"))
                    return

            shutil.copy2(tmp, out_path)
            if tmp != current_input:
                try: os.unlink(tmp)
                except: pass
            self.progress_queue.put(("done", f"Blur xong! → {out_path}"))

        self._run_in_thread(do_blur)