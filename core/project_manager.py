"""
Project manager: save/load a translation project as JSON.
Allows resuming work across sessions.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import srt
from datetime import timedelta


@dataclass
class ProjectData:
    video_path: str = ""
    output_path: str = ""
    source_language: str = "auto"
    target_language: str = "vi"
    translation_engine: str = "google"
    tts_engine: str = "edge-tts"
    tts_voice: str = "vi-VN-HoaiMyNeural"
    whisper_model: str = "base"
    keep_background: bool = True
    bg_volume: float = 0.15

    # Subtitle style
    subtitle_font: str = "Arial"
    subtitle_size: int = 24
    subtitle_color: str = "#FFFFFF"
    subtitle_outline: str = "#000000"
    subtitle_position: str = "bottom"
    burn_subtitles: bool = True

    # State tracking
    stage: str = "init"  # init → extracted → translated → synthesized → done
    srt_original: list = field(default_factory=list)     # list of {i, start, end, text}
    srt_translated: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Blur regions
    blur_regions: list = field(default_factory=list)     # [{x,y,w,h}]


def _srt_to_dicts(subtitles: list[srt.Subtitle]) -> list[dict]:
    return [
        {
            "index": s.index,
            "start": s.start.total_seconds(),
            "end": s.end.total_seconds(),
            "content": s.content,
        }
        for s in subtitles
    ]


def _dicts_to_srt(dicts: list[dict]) -> list[srt.Subtitle]:
    return [
        srt.Subtitle(
            index=d["index"],
            start=timedelta(seconds=d["start"]),
            end=timedelta(seconds=d["end"]),
            content=d["content"],
        )
        for d in dicts
    ]


class ProjectManager:
    def __init__(self, project_path: str = None):
        self.project_path = project_path
        self.data = ProjectData()

    def new_project(self, video_path: str) -> None:
        self.data = ProjectData(video_path=video_path)
        stem = Path(video_path).stem
        self.project_path = str(Path(video_path).parent / f"{stem}_project.vtproj")

    def save(self) -> None:
        if not self.project_path:
            raise RuntimeError("No project path set")
        self.data.updated_at = datetime.now().isoformat()
        d = asdict(self.data)
        with open(self.project_path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    def load(self, path: str) -> None:
        self.project_path = path
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.data = ProjectData(**{k: v for k, v in d.items() if k in ProjectData.__dataclass_fields__})

    def set_original_srt(self, subtitles: list[srt.Subtitle]) -> None:
        self.data.srt_original = _srt_to_dicts(subtitles)
        self.data.stage = "extracted"

    def set_translated_srt(self, subtitles: list[srt.Subtitle]) -> None:
        self.data.srt_translated = _srt_to_dicts(subtitles)
        self.data.stage = "translated"

    def get_original_srt(self) -> list[srt.Subtitle]:
        return _dicts_to_srt(self.data.srt_original)

    def get_translated_srt(self) -> list[srt.Subtitle]:
        return _dicts_to_srt(self.data.srt_translated)