from __future__ import annotations

import gc
import time
from pathlib import Path

from ..audio import get_audio_duration
from .base import ASRBackend, ModelSpec, TranscriptionResult


class TinyASRBackend(ASRBackend):
    """Adapter for Telegram TinyASR models via tinyasr-kit (CPU, INT4 Zipformer)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._transcriber = None
        self._device = "cpu"

    def load(self) -> None:
        if self._loaded:
            return
        try:
            from tinyasr_kit import Transcriber
            from tinyasr_kit.models import MODEL_FILES
        except ImportError as exc:
            raise RuntimeError(
                "tinyasr-kit is not installed. Run: uv sync --extra tinyasr"
            ) from exc

        self._device = "cpu"
        threads = self.spec.extra.get("threads")
        paragraphs = self.spec.extra.get("paragraphs", True)
        self._transcriber = Transcriber(
            threads=threads,
            paragraphs=paragraphs,
        )

        # Warm and cache the configured language pack (plus VAD/paragraph files)
        # so `asr pull tinyasr` downloads only the needed ~35 MB pack.
        lang = self.spec.language
        if lang and lang != "auto" and lang in MODEL_FILES:
            self._transcriber._recognizer(MODEL_FILES[lang])

        self._loaded = True

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> TranscriptionResult:
        if not self._loaded:
            self.load()
        assert self._transcriber is not None

        lang = language if language is not None else self.spec.language
        target_lang = None if (not lang or lang == "auto") else lang
        duration = get_audio_duration(audio_path)

        t0 = time.perf_counter()
        result = self._transcriber.transcribe(str(audio_path), language=target_lang)
        elapsed = time.perf_counter() - t0
        return TranscriptionResult(
            text=result.text.strip(),
            model=self.spec.name,
            language=result.language or lang or "auto",
            duration_sec=duration,
            elapsed_sec=elapsed,
            device=self._device,
        )

    def unload(self) -> None:
        self._transcriber = None
        self._loaded = False
        gc.collect()
