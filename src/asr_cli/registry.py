from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .backends import (
    ASRBackend,
    CohereBackend,
    FasterWhisperBackend,
    HFTransformersBackend,
    ModelSpec,
    TinyASRBackend,
)

BACKEND_MAP: dict[str, type[ASRBackend]] = {
    "cohere": CohereBackend,
    "hf": HFTransformersBackend,
    "transformers": HFTransformersBackend,
    "faster-whisper": FasterWhisperBackend,
    "tinyasr": TinyASRBackend,
}


def _detect_backend(model_id: str) -> str:
    lower = model_id.lower()
    if "cohere-transcribe" in lower:
        return "cohere"
    if "tinyasr" in lower:
        return "tinyasr"
    return "hf"


def find_models_file() -> Path:
    env_path = os.environ.get("ASR_MODELS_PATH")
    if env_path:
        return Path(env_path)

    cwd_candidate = Path.cwd() / "models.json"
    if cwd_candidate.is_file():
        return cwd_candidate

    # Fallback to repo root relative to src/asr_cli/registry.py
    repo_candidate = Path(__file__).resolve().parents[2] / "models.json"
    if repo_candidate.is_file():
        return repo_candidate

    raise FileNotFoundError(
        "Could not find models.json in current directory, repo root, or ASR_MODELS_PATH."
    )


def get_cached_hf_repos() -> set[str]:
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir()
        return {repo.repo_id for repo in info.repos}
    except Exception:
        return set()


class ModelRegistry:
    """Loads models.json and keeps a single active ASRBackend warm in memory."""

    def __init__(self, models_path: Path | None = None) -> None:
        self.models_path = models_path or find_models_file()
        self.default_model: str = ""
        self.specs: dict[str, ModelSpec] = {}
        self._lock = threading.Lock()
        self._active_name: str | None = None
        self._active_backend: ASRBackend | None = None
        self._last_activity: float | None = None
        self.reload()

    def reload(self) -> None:
        raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        self.default_model = raw.get("default", "")
        specs: dict[str, ModelSpec] = {}
        for name, cfg in raw.get("models", {}).items():
            known = {"backend", "model_id", "language", "transcript_mode", "description"}
            extra = {k: v for k, v in cfg.items() if k not in known}
            specs[name] = ModelSpec(
                name=name,
                backend=cfg["backend"],
                model_id=cfg["model_id"],
                language=cfg.get("language", "ar"),
                transcript_mode=cfg.get("transcript_mode", "clean"),
                description=cfg.get("description", ""),
                extra=extra,
            )
        self.specs = specs
        if not self.default_model and specs:
            self.default_model = next(iter(specs))

    def save(self) -> None:
        models_out: dict[str, dict[str, object]] = {}
        for name, spec in self.specs.items():
            entry: dict[str, object] = {
                "backend": spec.backend,
                "model_id": spec.model_id,
                "language": spec.language,
            }
            if spec.backend == "cohere" or spec.transcript_mode != "clean":
                entry["transcript_mode"] = spec.transcript_mode
            if spec.description:
                entry["description"] = spec.description
            entry.update(spec.extra)
            models_out[name] = entry

        payload = {"default": self.default_model, "models": models_out}
        self.models_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def set_default(self, name: str) -> ModelSpec:
        if name not in self.specs:
            available = ", ".join(self.specs.keys())
            raise KeyError(f"Unknown model '{name}'. Available: {available}")
        self.default_model = name
        self.save()
        return self.specs[name]

    def add_model(
        self,
        name: str,
        model_id: str,
        backend: str | None = None,
        language: str = "ar",
        transcript_mode: str = "clean",
        description: str = "",
    ) -> ModelSpec:
        resolved_backend = backend or _detect_backend(model_id)
        if resolved_backend not in BACKEND_MAP:
            raise ValueError(
                f"Unsupported backend '{resolved_backend}'. Supported: {', '.join(BACKEND_MAP)}"
            )
        spec = ModelSpec(
            name=name,
            backend=resolved_backend,
            model_id=model_id,
            language=language,
            transcript_mode=transcript_mode,
            description=description,
        )
        self.specs[name] = spec
        if not self.default_model:
            self.default_model = name
        self.save()
        return spec

    def remove_model(self, name: str) -> ModelSpec:
        if name not in self.specs:
            available = ", ".join(self.specs.keys())
            raise KeyError(f"Unknown model '{name}'. Available: {available}")
        if self._active_name == name:
            self.unload_active()
        spec = self.specs.pop(name)
        if self.default_model == name:
            self.default_model = next(iter(self.specs), "")
        self.save()
        return spec

    @property
    def active_model(self) -> str | None:
        return self._active_name

    @property
    def idle_seconds(self) -> float | None:
        if self._active_backend is None or self._last_activity is None:
            return None
        return round(max(0.0, time.monotonic() - self._last_activity), 1)

    def touch(self) -> None:
        if self._active_backend is not None:
            self._last_activity = time.monotonic()

    def get_status(self) -> dict[str, object]:
        cuda_ok = False
        vram_alloc_mb = 0.0
        vram_res_mb = 0.0
        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            if cuda_ok:
                vram_alloc_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
                vram_res_mb = round(torch.cuda.memory_reserved() / (1024**2), 1)
        except Exception:
            pass

        return {
            "status": "ok",
            "default_model": self.default_model,
            "loaded_model": self._active_name,
            "idle_seconds": self.idle_seconds,
            "cuda_available": cuda_ok,
            "vram_allocated_mb": vram_alloc_mb,
            "vram_reserved_mb": vram_res_mb,
        }

    def resolve_spec(self, name: str | None) -> ModelSpec:
        target = name or self.default_model
        if target in self.specs:
            return self.specs[target]
        # Allow passing an ad-hoc Hugging Face repo ID (e.g. org/model-name).
        if "/" in target:
            backend = _detect_backend(target)
            return ModelSpec(
                name=target,
                backend=backend,
                model_id=target,
                language="ar",
                description="Ad-hoc Hugging Face model",
            )
        available = ", ".join(self.specs.keys())
        raise KeyError(f"Unknown model '{target}'. Available: {available}")

    def get_backend(self, name: str | None = None) -> ASRBackend:
        spec = self.resolve_spec(name)
        with self._lock:
            if self._active_backend is not None and self._active_name == spec.name:
                self._last_activity = time.monotonic()
                return self._active_backend

            if self._active_backend is not None:
                self._active_backend.unload()
                self._active_backend = None
                self._active_name = None
                self._last_activity = None

            cls = BACKEND_MAP.get(spec.backend)
            if cls is None:
                raise ValueError(
                    f"Unsupported backend '{spec.backend}'. Supported: {', '.join(BACKEND_MAP)}"
                )

            backend = cls(spec)
            backend.load()
            self._active_backend = backend
            self._active_name = spec.name
            self._last_activity = time.monotonic()
            return backend

    def unload_active(self) -> None:
        with self._lock:
            if self._active_backend is not None:
                self._active_backend.unload()
                self._active_backend = None
                self._active_name = None
                self._last_activity = None
