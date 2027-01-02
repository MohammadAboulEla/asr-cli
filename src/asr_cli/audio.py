from __future__ import annotations

import math
import tempfile
import threading
import time
from collections.abc import Callable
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


def list_loopback_devices() -> list[tuple[int, str, bool]]:
    """Return (index, name, is_default) for Windows WASAPI loopback devices."""
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        return []

    pa = pyaudio.PyAudio()
    try:
        try:
            default_lb = pa.get_default_wasapi_loopback()
            default_idx = int(default_lb["index"])
        except Exception:
            default_idx = -1

        devices: list[tuple[int, str, bool]] = []
        for dev in pa.get_loopback_device_info_generator():
            idx = int(dev["index"])
            devices.append((idx, str(dev["name"]), idx == default_idx))
        return devices
    except Exception:
        return []
    finally:
        pa.terminate()


def _resample_to_mono_16k(
    pcm_int16: bytes,
    channels: int,
    src_rate: int,
    dst_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    samples = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        trimmed = (samples.size // channels) * channels
        samples = samples[:trimmed].reshape(-1, channels).mean(axis=1)
    if samples.size == 0 or src_rate == dst_rate:
        return np.ascontiguousarray(samples, dtype=np.float32)

    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(src_rate, dst_rate)
        resampled = resample_poly(samples, dst_rate // gcd, src_rate // gcd)
        return np.ascontiguousarray(resampled, dtype=np.float32)
    except Exception:
        out_len = max(1, int(round(samples.size * (dst_rate / src_rate))))
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)


class LoopbackStream:
    """Context manager capturing Windows WASAPI loopback audio as 16kHz mono float32."""

    def __init__(
        self,
        callback: Callable[[np.ndarray], None],
        device: int | None = None,
        target_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self._callback = callback
        self._device = device
        self._target_rate = target_rate
        self._pa = None
        self._stream = None
        self.device_name: str = ""

    def __enter__(self) -> LoopbackStream:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise RuntimeError(
                "System audio loopback requires pyaudiowpatch on Windows."
            ) from exc

        pa = pyaudio.PyAudio()
        try:
            if self._device is None:
                dev_info = pa.get_default_wasapi_loopback()
            else:
                dev_info = pa.get_device_info_by_index(self._device)
                if not dev_info.get("isLoopbackDevice", False):
                    raise ValueError(
                        f"Device index {self._device} ({dev_info.get('name')}) is not a "
                        "WASAPI loopback device. Run 'asr mics' to list valid loopback indices."
                    )

            src_rate = int(dev_info["defaultSampleRate"])
            channels = max(1, int(dev_info["maxInputChannels"]))
            self.device_name = str(dev_info["name"])

            def _pa_callback(in_data, _frame_count, _time_info, _status):
                if in_data:
                    mono = _resample_to_mono_16k(
                        in_data,
                        channels=channels,
                        src_rate=src_rate,
                        dst_rate=self._target_rate,
                    )
                    if mono.size > 0:
                        self._callback(mono)
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                input=True,
                input_device_index=int(dev_info["index"]),
                frames_per_buffer=max(256, int(src_rate * 0.1)),
                stream_callback=_pa_callback,
            )
            stream.start_stream()
            self._pa = pa
            self._stream = stream
            return self
        except Exception:
            pa.terminate()
            raise

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            finally:
                self._stream.close()
                self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None


def record_until_enter(
    output_path: Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    device: int | None = None,
    loopback: bool = False,
) -> tuple[Path | None, str]:
    """Record 16kHz mono audio from mic or WASAPI loopback until Enter.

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
        if loopback:
            with LoopbackStream(
                callback=lambda chunk: frames.append(chunk),
                device=device,
                target_rate=sample_rate,
            ):
                while not stop_event.is_set():
                    time.sleep(0.05)
        else:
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
