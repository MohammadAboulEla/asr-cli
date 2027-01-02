from __future__ import annotations

import asyncio
import json
import os
import signal
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .registry import ModelRegistry
from .streaming import LiveSession
from .translate import TranslationError, TranslationService


class ModelLoadRequest(BaseModel):
    model: str | None = None


def create_app(
    registry: ModelRegistry | None = None,
    idle_unload_minutes: float = 0.0,
    on_shutdown: Callable[[], None] | None = None,
) -> FastAPI:
    reg = registry or ModelRegistry()
    translator_service = TranslationService()
    active_requests = 0

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        watchdog_task: asyncio.Task[None] | None = None
        if idle_unload_minutes > 0:
            threshold_sec = idle_unload_minutes * 60.0
            check_interval = min(15.0, max(1.0, threshold_sec / 6.0))

            async def idle_watchdog() -> None:
                while True:
                    await asyncio.sleep(check_interval)
                    idle = reg.idle_seconds
                    if active_requests == 0 and idle is not None and idle >= threshold_sec:
                        await asyncio.to_thread(reg.unload_active)

            watchdog_task = asyncio.create_task(idle_watchdog())

        try:
            yield
        finally:
            if watchdog_task is not None:
                watchdog_task.cancel()
            translator_service.close()
            await asyncio.to_thread(reg.unload_active)

    app = FastAPI(
        title="asr-cli OpenAI-compatible ASR Server",
        version="0.1.0",
        lifespan=lifespan,
    )

    def _build_status() -> dict[str, object]:
        data = reg.get_status()
        data["active_requests"] = active_requests
        data["idle_unload_minutes"] = idle_unload_minutes
        return data

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "default_model": reg.default_model,
            "loaded_model": reg.active_model,
        }

    @app.get("/v1/status")
    def status() -> dict[str, object]:
        return _build_status()

    @app.get("/v1/models")
    def list_models() -> dict[str, object]:
        now = int(time.time())
        data = [
            {
                "id": spec.name,
                "object": "model",
                "created": now,
                "owned_by": spec.backend,
                "model_id": spec.model_id,
                "description": spec.description,
            }
            for spec in reg.specs.values()
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/models/load")
    async def load_model(body: ModelLoadRequest | None = None) -> dict[str, object]:
        target = body.model if body is not None else None
        try:
            await asyncio.to_thread(reg.get_backend, target)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _build_status()

    @app.post("/v1/models/unload")
    async def unload_model() -> dict[str, object]:
        if active_requests > 0:
            raise HTTPException(
                status_code=409,
                detail="Cannot unload model while transcription or streaming requests are active.",
            )
        await asyncio.to_thread(reg.unload_active)
        return _build_status()

    @app.post("/v1/shutdown")
    async def shutdown() -> dict[str, str]:
        loop = asyncio.get_running_loop()

        def _trigger_shutdown() -> None:
            if on_shutdown is not None:
                on_shutdown()
            else:
                os.kill(os.getpid(), signal.SIGTERM)

        loop.call_later(0.2, _trigger_shutdown)
        return {"status": "shutting_down"}

    async def _run_transcription(
        file: UploadFile,
        model: str | None,
        language: str | None,
        response_format: str,
        transcript_mode: str | None,
        translate_to: str | None,
        translator: str,
    ):
        nonlocal active_requests
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        tmp_path: Path | None = None
        active_requests += 1
        try:
            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            tmp.write(content)
            tmp.close()
            tmp_path = Path(tmp.name)

            backend = await asyncio.to_thread(reg.get_backend, model)
            result = await asyncio.to_thread(
                backend.transcribe,
                tmp_path,
                language=language,
                transcript_mode=transcript_mode,
            )
            reg.touch()

            tr_result = None
            tr_error: str | None = None
            if translate_to:
                try:
                    tr_result = await asyncio.to_thread(
                        translator_service.translate,
                        result.text,
                        target_lang=translate_to,
                        source_lang=result.language,
                        provider=translator,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except TranslationError as exc:
                    tr_error = str(exc)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            active_requests -= 1
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        out_text = tr_result.text if tr_result is not None else result.text
        if response_format == "text":
            return PlainTextResponse(out_text)
        if response_format == "verbose_json":
            payload: dict[str, object] = {
                "text": out_text,
                "model": result.model,
                "language": result.language,
                "duration": round(result.duration_sec, 3),
                "elapsed": round(result.elapsed_sec, 3),
                "rtf": round(result.rtf, 3),
                "device": result.device,
            }
            if tr_result is not None:
                payload["original_text"] = result.text
                payload["translated_to"] = tr_result.target_lang
                payload["translator"] = tr_result.provider
                payload["translate_elapsed"] = round(tr_result.elapsed_sec, 3)
            elif tr_error is not None:
                payload["translation_error"] = tr_error
            return payload

        payload = {"text": out_text}
        if tr_result is not None:
            payload["original_text"] = result.text
            payload["translated_to"] = tr_result.target_lang
            payload["translator"] = tr_result.provider
        elif tr_error is not None:
            payload["translation_error"] = tr_error
        return payload

    @app.post("/v1/audio/transcriptions")
    async def transcribe(
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
        transcript_mode: Annotated[str | None, Form()] = None,
        translate_to: Annotated[str | None, Form()] = None,
        translator: Annotated[str, Form()] = "auto",
    ):
        return await _run_transcription(
            file=file,
            model=model,
            language=language,
            response_format=response_format,
            transcript_mode=transcript_mode,
            translate_to=translate_to,
            translator=translator,
        )

    @app.post("/v1/audio/translations")
    async def translations(
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
        transcript_mode: Annotated[str | None, Form()] = None,
        target_language: Annotated[str, Form()] = "en",
        translator: Annotated[str, Form()] = "auto",
    ):
        return await _run_transcription(
            file=file,
            model=model,
            language=language,
            response_format=response_format,
            transcript_mode=transcript_mode,
            translate_to=target_language,
            translator=translator,
        )

    @app.websocket("/v1/audio/stream")
    async def audio_stream(
        ws: WebSocket,
        model: str | None = None,
        language: str | None = None,
        transcript_mode: str | None = None,
        interval: float = 1.5,
        translate_to: str | None = None,
        translator: str = "auto",
    ) -> None:
        """Live streaming ASR over WebSocket.

        Client sends binary 16kHz mono PCM16 frames while speaking, and JSON
        control frames: {"type": "commit"} or {"type": "reset"}.
        Server sends JSON frames: {"type": "partial", "text": "..."} and
        {"type": "final", "text": "...", "elapsed": 0.35}.
        """
        nonlocal active_requests
        await ws.accept()
        active_requests += 1
        try:
            try:
                backend = await asyncio.to_thread(reg.get_backend, model)
            except Exception as exc:
                await ws.send_json({"type": "error", "detail": str(exc)})
                await ws.close(code=1011)
                return

            session = LiveSession(
                backend=backend,
                language=language,
                transcript_mode=transcript_mode,
            )
            await ws.send_json({"type": "ready", "model": backend.spec.name})

            stop_event = asyncio.Event()

            async def partial_loop() -> None:
                step = max(0.5, interval)
                while not stop_event.is_set():
                    await asyncio.sleep(step)
                    if stop_event.is_set():
                        break
                    text, changed = await asyncio.to_thread(session.poll_partial)
                    reg.touch()
                    if changed and text:
                        await ws.send_json({"type": "partial", "text": text})

            poller = asyncio.create_task(partial_loop())
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("bytes"):
                        session.push_pcm16_bytes(msg["bytes"])
                        reg.touch()
                    elif msg.get("text"):
                        try:
                            payload = json.loads(msg["text"])
                        except json.JSONDecodeError:
                            continue
                        action = payload.get("type")
                        if action == "commit":
                            final_text, dur, elapsed = await asyncio.to_thread(session.commit)
                            reg.touch()
                            frame: dict[str, object] = {
                                "type": "final",
                                "text": final_text,
                                "duration": round(dur, 2),
                                "elapsed": round(elapsed, 2),
                            }
                            if translate_to and final_text:
                                try:
                                    tr_res = await asyncio.to_thread(
                                        translator_service.translate,
                                        final_text,
                                        target_lang=translate_to,
                                        source_lang=language or backend.spec.language or "auto",
                                        provider=translator,
                                    )
                                    frame["original_text"] = final_text
                                    frame["text"] = tr_res.text
                                    frame["translated_to"] = tr_res.target_lang
                                    frame["translator"] = tr_res.provider
                                    frame["translate_elapsed"] = round(tr_res.elapsed_sec, 3)
                                except (TranslationError, ValueError) as exc:
                                    frame["translation_error"] = str(exc)
                            await ws.send_json(frame)
                        elif action == "reset":
                            session.reset()
                            reg.touch()
                            await ws.send_json({"type": "reset"})
            except WebSocketDisconnect:
                pass
            finally:
                stop_event.set()
                poller.cancel()
        finally:
            active_requests -= 1

    return app
