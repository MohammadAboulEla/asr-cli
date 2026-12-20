from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from ..audio import get_audio_duration
from .base import ASRBackend, ModelSpec, TranscriptionResult


class HFTransformersBackend(ASRBackend):
    """Generic Hugging Face automatic-speech-recognition pipeline adapter."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._pipe = None
        self._device = "cpu"

    def load(self) -> None:
        if self._loaded:
            return
        from transformers import pipeline

        if torch.cuda.is_available():
            self._device = "cuda"
            dtype = torch.float16
            device_arg: int | str = 0
        else:
            self._device = "cpu"
            dtype = torch.float32
            device_arg = "cpu"

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.spec.model_id,
            device=device_arg,
            dtype=dtype,
            model_kwargs={"use_kernels": False},
            trust_remote_code=True,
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
        assert self._pipe is not None

        lang = language if language is not None else self.spec.language
        duration = get_audio_duration(audio_path)

        t0 = time.perf_counter()
        call_kwargs: dict[str, object] = {}
        if lang and lang != "auto":
            call_kwargs["generate_kwargs"] = {"language": lang}

        try:
            out = self._pipe(str(audio_path), **call_kwargs)
        except TypeError:
            # Non-Whisper ASR models (e.g. Wav2Vec2/CTC) ignore generate_kwargs.
            out = self._pipe(str(audio_path))

        text = out.get("text", "").strip() if isinstance(out, dict) else str(out).strip()
        elapsed = time.perf_counter() - t0
        return TranscriptionResult(
            text=text,
            model=self.spec.name,
            language=lang or "auto",
            duration_sec=duration,
            elapsed_sec=elapsed,
            device=self._device,
        )

    def unload(self) -> None:
        self._pipe = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
