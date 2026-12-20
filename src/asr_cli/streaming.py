from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import DEFAULT_SAMPLE_RATE
from .backends.base import ASRBackend


class LiveSession:
    """Thread-safe rolling-buffer streaming session for a single paragraph.

    Appends incoming 16kHz float32 audio continuously without dropping samples.
    Live partial updates transcribe the active buffer; if a paragraph exceeds
    `max_window_sec`, the leading portion is finalized into `committed_text` so
    latency stays constant even during multi-minute monologues.
    """

    def __init__(
        self,
        backend: ASRBackend,
        language: str | None = None,
        transcript_mode: str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        max_window_sec: float = 25.0,
        min_audio_sec: float = 0.6,
    ) -> None:
        self.backend = backend
        self.language = language
        self.transcript_mode = transcript_mode
        self.sample_rate = sample_rate
        self.max_window_sec = max_window_sec
        self.min_audio_sec = min_audio_sec

        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._total_samples: int = 0
        self._dirty: bool = False
        self._committed_parts: list[str] = []
        self._last_partial: str = ""

    def push_float32(self, chunk: np.ndarray) -> None:
        arr = np.array(chunk, dtype=np.float32, copy=True).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            self._frames.append(arr)
            self._total_samples += arr.size
            self._dirty = True

    def push_pcm16_bytes(self, data: bytes) -> None:
        if not data:
            return
        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        self.push_float32(pcm)

    def _transcribe_array(self, audio: np.ndarray) -> tuple[str, float]:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        wav_path = Path(tmp.name)
        try:
            sf.write(str(wav_path), audio, self.sample_rate, subtype="PCM_16")
            res = self.backend.transcribe(
                wav_path,
                language=self.language,
                transcript_mode=self.transcript_mode,
            )
            return res.text.strip(), res.elapsed_sec
        finally:
            wav_path.unlink(missing_ok=True)

    def _join_with_committed(self, active_text: str) -> str:
        parts = [*self._committed_parts]
        if active_text:
            parts.append(active_text)
        return " ".join(parts).strip()

    def poll_partial(self) -> tuple[str, bool]:
        """Transcribe current active buffer if new audio arrived.

        Returns (full_live_text, updated).
        """
        with self._lock:
            if not self._dirty or self._total_samples < int(self.sample_rate * self.min_audio_sec):
                return self._last_partial, False

            audio = np.concatenate(self._frames, axis=0)
            self._dirty = False

            # If active buffer exceeds max_window_sec, checkpoint the leading
            # segment so transcription stays fast for long paragraphs.
            checkpoint = False
            max_samples = int(self.sample_rate * self.max_window_sec)
            if audio.size >= max_samples:
                checkpoint = True
                self._frames.clear()
                self._total_samples = 0

        text, _ = self._transcribe_array(audio)
        with self._lock:
            if checkpoint and text:
                self._committed_parts.append(text)
                full = self._join_with_committed("")
            else:
                full = self._join_with_committed(text)
            changed = full != self._last_partial
            self._last_partial = full
            return full, changed

    def commit(self) -> tuple[str, float, float]:
        """Finalize the current paragraph and reset the buffer.

        Returns (final_text, audio_duration_sec, elapsed_sec).
        """
        t0 = time.perf_counter()
        with self._lock:
            frames = list(self._frames)
            committed = list(self._committed_parts)
            self._frames.clear()
            self._total_samples = 0
            self._dirty = False
            self._committed_parts.clear()
            self._last_partial = ""

        tail_text = ""
        tail_dur = 0.0
        if frames:
            audio = np.concatenate(frames, axis=0)
            tail_dur = audio.size / self.sample_rate
            if tail_dur >= 0.15:
                tail_text, _ = self._transcribe_array(audio)

        parts = [*committed]
        if tail_text:
            parts.append(tail_text)
        final_text = " ".join(parts).strip()
        elapsed = time.perf_counter() - t0
        return final_text, tail_dur, elapsed

    def reset(self) -> None:
        with self._lock:
            self._frames.clear()
            self._total_samples = 0
            self._dirty = False
            self._committed_parts.clear()
            self._last_partial = ""
