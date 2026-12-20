from __future__ import annotations

import gc
import inspect
import time
from pathlib import Path

import torch

from ..audio import get_audio_duration
from .base import ASRBackend, ModelSpec, TranscriptionResult


class CohereBackend(ASRBackend):
    """Adapter for CohereLabs/cohere-transcribe-* models via Hugging Face transformers."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = torch.float32

    def load(self) -> None:
        if self._loaded:
            return
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if torch.cuda.is_available():
            self._device = "cuda"
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._device = "cpu"
            self._dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(
            self.spec.model_id,
            trust_remote_code=True,
        )
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.spec.model_id,
            dtype=self._dtype,
            device_map=self._device,
            use_kernels=False,
            trust_remote_code=True,
        )
        self._model.eval()
        self._loaded = True

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> TranscriptionResult:
        if not self._loaded:
            self.load()

        assert self._processor is not None and self._model is not None

        lang = language if language is not None else self.spec.language
        mode = transcript_mode or self.spec.transcript_mode or "clean"
        duration = get_audio_duration(audio_path)

        t0 = time.perf_counter()

        req_kwargs: dict[str, object] = {"audio": str(audio_path)}
        sig = inspect.signature(self._processor.apply_transcription_request)
        if "language" in sig.parameters and lang and lang != "auto":
            req_kwargs["language"] = lang
        if "transcript_mode" in sig.parameters and mode:
            req_kwargs["transcript_mode"] = mode

        inputs = self._processor.apply_transcription_request(**req_kwargs)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        with torch.inference_mode():
            outputs = self._model.generate(**inputs)

        decoded = self._processor.decode(outputs, skip_special_tokens=True)
        if isinstance(decoded, list):
            text = " ".join(part.strip() for part in decoded if part).strip()
        else:
            text = str(decoded).strip()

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
        self._model = None
        self._processor = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
