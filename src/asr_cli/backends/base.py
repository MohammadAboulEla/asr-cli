from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ModelSpec:
    name: str
    backend: str
    model_id: str
    language: str = "ar"
    transcript_mode: str = "clean"
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    model: str
    language: str
    duration_sec: float
    elapsed_sec: float
    device: str

    @property
    def rtf(self) -> float:
        """Real-time factor (elapsed / audio duration); lower is faster."""
        return self.elapsed_sec / self.duration_sec if self.duration_sec > 0 else 0.0


class ASRBackend(ABC):
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file and return text + timing metadata."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and GPU memory."""
