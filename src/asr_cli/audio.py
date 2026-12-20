from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

DEFAULT_SAMPLE_RATE = 16000


def get_audio_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        return 0.0


def list_input_devices() -> list[tuple[int, str, bool]]:
    """Return (index, name, is_default) for all available audio input devices."""
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    devices: list[tuple[int, str, bool]] = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append((idx, str(dev["name"]), idx == default_in))
    return devices


def record_until_enter(
    output_path: Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    device: int | None = None,
) -> tuple[Path | None, str]:
    """Record 16kHz mono audio from the mic until Enter.

    Returns (wav_path, action) where action is 'save', 'redo', or 'quit'.
    """
    frames: list[np.ndarray] = []
    stop_event = threading.Event()
    action = "save"

    def callback(indata: np.ndarray, _frame_count: int, _time_info: object, status: sd.CallbackFlags) -> None:
        frames.append(indata.copy())

    def wait_for_enter() -> None:
        nonlocal action
        try:
            cmd = input().strip().lower()
            if cmd in {"q", "quit", "exit"}:
                action = "quit"
            elif cmd in {"r", "redo", "retry"}:
                action = "redo"
        except EOFError:
            action = "quit"
        stop_event.set()

    waiter = threading.Thread(target=wait_for_enter, daemon=True)
    waiter.start()

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
            callback=callback,
        ):
            while not stop_event.is_set():
                time.sleep(0.05)
    except KeyboardInterrupt:
        return None, "quit"

    if action != "save" or not frames:
        return None, action

    audio = np.concatenate(frames, axis=0)
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        output_path = Path(tmp.name)

    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    return output_path, "save"
