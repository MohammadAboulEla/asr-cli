from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from ..audio import get_audio_duration
from .base import ASRBackend, ModelSpec, TranscriptionResult


class FasterWhisperBackend(ASRBackend):
    """Adapter for CTranslate2 faster-whisper models."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        if self._loaded:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: uv sync --extra whisper"
            ) from exc

        if torch.cuda.is_available():
            self._device = "cuda"
            compute_type = "float16"
        else:
            self._device = "cpu"
            compute_type = "int8"

        self._model = WhisperModel(
            self.spec.model_id,
            device=self._device,
            compute_type=compute_type,
        )
        self._loaded = True

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> TranscriptionResult:
        if not self._loaded:
            self.load()
        assert self._model is not None

        lang = language if language is not None else self.spec.language
        duration = get_audio_duration(audio_path)

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            str(audio_path),
            language=None if (not lang or lang == "auto") else lang,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed = time.perf_counter() - t0
        return TranscriptionResult(
            text=text,
            model=self.spec.name,
            language=info.language or lang or "auto",
            duration_sec=duration,
            elapsed_sec=elapsed,
            device=self._device,
        )

    def unload(self) -> None:
        self._model = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
