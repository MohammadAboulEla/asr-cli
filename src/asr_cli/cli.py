from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from .audio import (
    DEFAULT_SAMPLE_RATE,
    LoopbackStream,
    list_input_devices,
    list_loopback_devices,
    record_until_enter,
)
from .registry import ModelRegistry, get_cached_hf_repos
from .streaming import LiveSession
from .translate import TranslationError, TranslationResult, TranslationService

# Ensure UTF-8 output on Windows consoles for Arabic text.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

app = typer.Typer(
    name="asr",
    help="Pluggable local ASR CLI and OpenAI-compatible server.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    epilog=(
        "[bold]Examples:[/bold]\n\n"
        "  asr record                                  Record from mic and transcribe\n\n"
        "  asr record -t en                            Record Arabic, output English\n\n"
        "  asr record -t en --bilingual                Output both original and English\n\n"
        "  asr record --loopback                       Capture system audio (e.g. YouTube)\n\n"
        "  asr dictate --live --loopback -t en -o output/notes.md  Live YouTube notes\n\n"
        "  asr dictate --live -t en -o output/draft.md Live dictation with translation on save\n\n"
        "  asr transcribe sample.wav -t en             Transcribe a file and translate to English\n\n"
        "  asr test-translate                          Benchmark free translation providers\n\n"
        "  asr serve --preload cohere-nano             Start OpenAI-compatible HTTP/WS server\n\n"
        "  asr help -v                                 Full commands, flags & server endpoints"
    ),
)
console = Console()


def _translate_text(
    service: TranslationService,
    text: str,
    target_lang: str,
    source_lang: str,
    provider: str,
) -> TranslationResult | None:
    try:
        return service.translate(
            text,
            target_lang=target_lang,
            source_lang=source_lang,
            provider=provider,
        )
    except (TranslationError, ValueError) as exc:
        console.print(f"[yellow]Translation failed ({exc}); using original text.[/yellow]")
        return None


@app.command()
def info() -> None:
    """Show Python, PyTorch, CUDA GPU, and default microphone info."""
    import sounddevice as sd
    import torch

    table = Table(title="Environment Info")
    table.add_column("Item", style="cyan")
    table.add_column("Value")

    table.add_row("Python", sys.version.split()[0])
    table.add_row("PyTorch", torch.__version__)
    cuda_ok = torch.cuda.is_available()
    table.add_row("CUDA available", "Yes" if cuda_ok else "No")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        table.add_row("GPU", f"{props.name} ({vram_gb:.1f} GB VRAM)")
    try:
        dev = sd.query_devices(kind="input")
        table.add_row("Default Mic", str(dev["name"]))
    except Exception as exc:
        table.add_row("Default Mic", f"Unavailable ({exc})")

    console.print(table)


@app.command()
def mics() -> None:
    """List available microphone input devices and WASAPI loopback output devices."""
    table = Table(title="Audio Input Devices")
    table.add_column("Index", style="cyan")
    table.add_column("Default")
    table.add_column("Name")
    for idx, name, is_default in list_input_devices():
        table.add_row(str(idx), "*" if is_default else "", name)
    console.print(table)

    lb_devices = list_loopback_devices()
    if lb_devices:
        lb_table = Table(title="System Audio Loopback Devices (--loopback)")
        lb_table.add_column("Index", style="cyan")
        lb_table.add_column("Default")
        lb_table.add_column("Name")
        for idx, name, is_default in lb_devices:
            lb_table.add_row(str(idx), "*" if is_default else "", name)
        console.print(lb_table)


@app.command()
def models() -> None:
    """List configured models from models.json and local cache status."""
    reg = ModelRegistry()
    cached = get_cached_hf_repos()

    table = Table(title=f"Configured Models ({reg.models_path.name})")
    table.add_column("Name", style="cyan")
    table.add_column("Backend")
    table.add_column("Model ID")
    table.add_column("Cached")
    table.add_column("Description")

    for spec in reg.specs.values():
        label = f"* {spec.name}" if spec.name == reg.default_model else spec.name
        is_cached = "Yes" if spec.model_id in cached else "No"
        table.add_row(label, spec.backend, spec.model_id, is_cached, spec.description)

    console.print(table)


@app.command()
def use(
    model: str = typer.Argument(..., help="Model alias from models.json to set as default"),
) -> None:
    """Set the default model in models.json."""
    reg = ModelRegistry()
    try:
        spec = reg.set_default(model)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Default model set to[/green] [bold]{spec.name}[/bold] ({spec.model_id})")


@app.command()
def add(
    alias: str = typer.Argument(..., help="Short alias name (e.g. whisper-ar)"),
    model_id: str = typer.Argument(..., help="Hugging Face repo ID or faster-whisper model name"),
    backend: Optional[str] = typer.Option(None, "-b", "--backend", help="Backend: cohere, hf, faster-whisper, tinyasr (auto-detected if omitted)"),
    language: str = typer.Option("ar", "-l", "--language", help="Default language code"),
    mode: str = typer.Option("clean", "--mode", help="Transcript mode for Cohere models: clean or verbatim"),
    desc: str = typer.Option("", "--desc", help="Short description"),
) -> None:
    """Add or update a model entry in models.json."""
    reg = ModelRegistry()
    try:
        spec = reg.add_model(
            name=alias,
            model_id=model_id,
            backend=backend,
            language=language,
            transcript_mode=mode,
            description=desc,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Saved model[/green] [bold]{spec.name}[/bold] -> {spec.model_id} (backend={spec.backend})"
    )


@app.command()
def remove(
    alias: str = typer.Argument(..., help="Model alias to remove from models.json"),
) -> None:
    """Remove a model entry from models.json."""
    reg = ModelRegistry()
    try:
        spec = reg.remove_model(alias)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Removed model[/green] [bold]{spec.name}[/bold]")
    if reg.default_model:
        console.print(f"[dim]Current default: {reg.default_model}[/dim]")


@app.command()
def pull(
    model: Optional[str] = typer.Argument(None, help="Model alias or HF repo ID (defaults to default model)"),
) -> None:
    """Download/cache model weights locally without starting recording."""
    reg = ModelRegistry()
    try:
        spec = reg.resolve_spec(model)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"[dim]Pulling {spec.name} ({spec.model_id})...[/dim]")
    if spec.backend in {"faster-whisper", "tinyasr"}:
        reg.get_backend(spec.name)
        reg.unload_active()
        console.print(f"[green]Cached[/green] {spec.name} ({spec.model_id})")
        return

    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(repo_id=spec.model_id)
    console.print(f"[green]Cached[/green] {spec.name} at [dim]{local_dir}[/dim]")


@app.command()
def transcribe(
    audio_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audio file path"),
    model: Optional[str] = typer.Option(None, "-m", "--model", help="Model alias or HF repo ID"),
    language: Optional[str] = typer.Option(None, "-l", "--language", help="Language code (e.g. ar, en, auto)"),
    mode: Optional[str] = typer.Option(None, "--mode", help="Transcript mode: clean or verbatim"),
    translate: Optional[str] = typer.Option(None, "-t", "--translate", help="Translate output to target language code (e.g. en, fr)"),
    translator: str = typer.Option("auto", "--translator", help="Translation provider: auto (google -> microsoft -> bing), google, microsoft, bing"),
    bilingual: bool = typer.Option(False, "--bilingual", help="With -t/--translate, output both original and translated text"),
    as_json: bool = typer.Option(False, "--json", help="Print JSON output"),
) -> None:
    """Transcribe an audio file using the selected model."""
    reg = ModelRegistry()
    console.print(f"[dim]Loading {model or reg.default_model}...[/dim]")
    backend = reg.get_backend(model)
    with console.status(f"Transcribing with {backend.spec.name}..."):
        res = backend.transcribe(audio_path, language=language, transcript_mode=mode)

    tr_res: TranslationResult | None = None
    if translate:
        tr_service = TranslationService()
        try:
            with console.status(f"Translating to {translate}..."):
                tr_res = _translate_text(tr_service, res.text, translate, res.language, translator)
        finally:
            tr_service.close()

    if as_json:
        payload: dict[str, object] = {
            "text": tr_res.text if tr_res is not None else res.text,
            "model": res.model,
            "language": res.language,
            "duration_sec": round(res.duration_sec, 3),
            "elapsed_sec": round(res.elapsed_sec, 3),
            "rtf": round(res.rtf, 3),
            "device": res.device,
        }
        if tr_res is not None:
            payload["original_text"] = res.text
            payload["translated_to"] = tr_res.target_lang
            payload["translator"] = tr_res.provider
            payload["translate_elapsed_sec"] = round(tr_res.elapsed_sec, 3)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if tr_res is not None:
        if bilingual:
            console.print(f"[dim]{res.text}[/dim]")
        console.print(tr_res.text)
    else:
        console.print(res.text)

    meta = (
        f"{res.model} | {res.device} | audio {res.duration_sec:.2f}s | "
        f"elapsed {res.elapsed_sec:.2f}s | RTF {res.rtf:.2f}x"
    )
    if tr_res is not None:
        meta += f" | {tr_res.provider} {tr_res.elapsed_sec:.2f}s"
    console.print(f"[dim]{meta}[/dim]")


@app.command()
def record(
    model: Optional[str] = typer.Option(None, "-m", "--model", help="Model alias or HF repo ID"),
    language: Optional[str] = typer.Option(None, "-l", "--language", help="Language code (e.g. ar, en, auto)"),
    mode: Optional[str] = typer.Option(None, "--mode", help="Transcript mode: clean or verbatim"),
    translate: Optional[str] = typer.Option(None, "-t", "--translate", help="Translate output to target language code (e.g. en, fr)"),
    translator: str = typer.Option("auto", "--translator", help="Translation provider: auto (google -> microsoft -> bing), google, microsoft, bing"),
    bilingual: bool = typer.Option(False, "--bilingual", help="With -t/--translate, output both original and translated text"),
    save_wav: Optional[Path] = typer.Option(None, "-o", "--save-wav", help="Optional path to keep the WAV file"),
    device: Optional[int] = typer.Option(None, "-d", "--device", help="Input mic index (or loopback index with --loopback; see: asr mics)"),
    loopback: bool = typer.Option(False, "--loopback", help="Capture system audio (e.g. YouTube/speakers) via Windows WASAPI loopback"),
) -> None:
    """Record from microphone (or system audio with --loopback) until Enter, then transcribe."""
    reg = ModelRegistry()
    console.print(f"[dim]Loading {model or reg.default_model}...[/dim]")
    backend = reg.get_backend(model)

    if loopback:
        console.print(
            "[bold green]Recording system audio (loopback)...[/bold green] "
            "Press [bold]Enter[/bold] to stop."
        )
    else:
        console.print("[bold green]Recording...[/bold green] Speak now and press [bold]Enter[/bold] to stop.")
    wav_path, action = record_until_enter(output_path=save_wav, device=device, loopback=loopback)
    if action != "save" or wav_path is None:
        console.print("[dim]Cancelled.[/dim]")
        return
    try:
        with console.status(f"Transcribing with {backend.spec.name}..."):
            res = backend.transcribe(wav_path, language=language, transcript_mode=mode)
        tr_res: TranslationResult | None = None
        if translate:
            tr_service = TranslationService()
            try:
                with console.status(f"Translating to {translate}..."):
                    tr_res = _translate_text(tr_service, res.text, translate, res.language, translator)
            finally:
                tr_service.close()

        console.print()
        if tr_res is not None:
            if bilingual:
                console.print(f"[dim]{res.text}[/dim]")
            console.print(tr_res.text)
        else:
            console.print(res.text)

        meta = (
            f"{res.model} | {res.device} | audio {res.duration_sec:.2f}s | "
            f"elapsed {res.elapsed_sec:.2f}s | RTF {res.rtf:.2f}x"
        )
        if tr_res is not None:
            meta += f" | {tr_res.provider} {tr_res.elapsed_sec:.2f}s"
        console.print(f"[dim]{meta}[/dim]")
        if save_wav:
            console.print(f"[dim]Saved audio to {save_wav}[/dim]")
    finally:
        if save_wav is None and wav_path.exists():
            wav_path.unlink(missing_ok=True)


@app.command()
def dictate(
    model: Optional[str] = typer.Option(None, "-m", "--model", help="Model alias or HF repo ID"),
    language: Optional[str] = typer.Option(None, "-l", "--language", help="Language code (e.g. ar, en, auto)"),
    mode: Optional[str] = typer.Option(None, "--mode", help="Transcript mode: clean or verbatim"),
    translate: Optional[str] = typer.Option(None, "-t", "--translate", help="Translate finalized paragraphs to target language code (e.g. en, fr)"),
    translator: str = typer.Option("auto", "--translator", help="Translation provider: auto (google -> microsoft -> bing), google, microsoft, bing"),
    bilingual: bool = typer.Option(False, "--bilingual", help="With -t/--translate, output both original and translated text"),
    output_md: Optional[Path] = typer.Option(None, "-o", "--output", help="Write paragraphs to a Markdown file (overwrites by default)"),
    append: bool = typer.Option(False, "-a", "--append", help="Append to output file instead of overwriting"),
    device: Optional[int] = typer.Option(None, "-d", "--device", help="Input mic index (or loopback index with --loopback; see: asr mics)"),
    loopback: bool = typer.Option(False, "--loopback", help="Capture system audio (e.g. YouTube/speakers) via Windows WASAPI loopback"),
    live: bool = typer.Option(False, "--live", help="Show live rolling transcription while speaking"),
    interval: float = typer.Option(1.5, "--interval", help="Seconds between live preview updates (with --live)"),
) -> None:
    """Paragraph-by-paragraph dictation: press Enter after each paragraph, or 'q' + Enter / Ctrl+C to finish."""
    reg = ModelRegistry()
    console.print(f"[dim]Loading {model or reg.default_model}...[/dim]")
    backend = reg.get_backend(model)

    tr_service = TranslationService() if translate else None
    mode_label = f"live every {interval}s" if live else "press-Enter"
    tr_label = f", translate->{translate} ({translator})" if translate else ""
    console.print(
        f"[bold green]Dictation ready[/bold green] ({backend.spec.name}, {mode_label}{tr_label}). "
        "[bold]Enter[/bold] = save paragraph | [bold]r + Enter[/bold] = redo previous | "
        "[bold]q + Enter[/bold] / [bold]Ctrl+C[/bold] = quit."
    )
    paragraph_num = 1
    written_bytes: list[int] = []

    if output_md and not append:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text("", encoding="utf-8")

    def append_paragraph(text: str) -> None:
        if not output_md:
            return
        chunk = (text + "\n\n").encode("utf-8")
        with output_md.open("ab") as fh:
            fh.write(chunk)
        written_bytes.append(len(chunk))

    def emit_paragraph(orig_text: str, source_lang: str, timing_note: str) -> None:
        nonlocal paragraph_num
        tr_res: TranslationResult | None = None
        if tr_service is not None and translate:
            with console.status(f"Translating to {translate}..."):
                tr_res = _translate_text(tr_service, orig_text, translate, source_lang, translator)

        if tr_res is not None:
            if bilingual:
                console.print(f"[dim]{orig_text}[/dim]")
                console.print(tr_res.text)
                append_paragraph(f"{orig_text}\n\n{tr_res.text}")
            else:
                console.print(tr_res.text)
                append_paragraph(tr_res.text)
            console.print(f"[dim]({timing_note} | {tr_res.provider} {tr_res.elapsed_sec:.2f}s)[/dim]")
        else:
            console.print(orig_text)
            console.print(f"[dim]({timing_note})[/dim]")
            append_paragraph(orig_text)
        paragraph_num += 1

    def undo_last_paragraph() -> None:
        nonlocal paragraph_num
        if paragraph_num <= 1:
            console.print("[yellow]Restarting Paragraph 1...[/yellow]")
            return
        paragraph_num -= 1
        if output_md and written_bytes:
            n_bytes = written_bytes.pop()
            if output_md.exists():
                size = output_md.stat().st_size
                with output_md.open("r+b") as fh:
                    fh.truncate(max(0, size - n_bytes))
        console.print(f"[yellow]Removed Paragraph {paragraph_num}. Re-recording it now...[/yellow]")

    try:
        if not live:
            while True:
                hint = "Enter = transcribe, r = redo last, q = quit" if paragraph_num > 1 else "Enter = transcribe, r = restart, q = quit"
                console.print(f"\n[bold cyan][Paragraph {paragraph_num}][/bold cyan] Recording... ({hint})")
                wav_path, action = record_until_enter(device=device, loopback=loopback)
                if action == "quit":
                    console.print("[dim]Dictation stopped.[/dim]")
                    break
                if action == "redo":
                    undo_last_paragraph()
                    continue
                if wav_path is None:
                    continue
                try:
                    with console.status("Transcribing..."):
                        res = backend.transcribe(wav_path, language=language, transcript_mode=mode)
                    if res.text:
                        emit_paragraph(
                            res.text,
                            res.language,
                            f"audio {res.duration_sec:.1f}s -> {res.elapsed_sec:.2f}s",
                        )
                    else:
                        console.print("[dim](empty transcript, skipped)[/dim]")
                finally:
                    wav_path.unlink(missing_ok=True)
            return

        # Live rolling-buffer mode (shares LiveSession with WS /v1/audio/stream).
        import sounddevice as sd

        session = LiveSession(backend=backend, language=language, transcript_mode=mode)
        step = max(0.5, interval)

        def finalize_and_emit() -> bool:
            final_text, _dur, elapsed = session.commit()
            if final_text:
                console.print(f"\n[bold cyan][Paragraph {paragraph_num}][/bold cyan]")
                emit_paragraph(
                    final_text,
                    language or backend.spec.language or "auto",
                    f"finalized in {elapsed:.2f}s",
                )
                return True
            return False

        while True:
            stop_event = threading.Event()
            cmd_state = {"action": "save"}

            def wait_enter(ev: threading.Event = stop_event, st: dict[str, str] = cmd_state) -> None:
                try:
                    cmd = input().strip().lower()
                    if cmd in {"q", "quit", "exit"}:
                        st["action"] = "quit"
                    elif cmd in {"r", "redo", "retry"}:
                        st["action"] = "redo"
                except EOFError:
                    st["action"] = "quit"
                ev.set()

            def audio_cb(indata, _frames, _time_info, _status) -> None:
                session.push_float32(indata.copy())

            waiter = threading.Thread(target=wait_enter, daemon=True)
            waiter.start()

            hint = "Enter = save, r = redo last, q = quit" if paragraph_num > 1 else "Enter = save, r = restart, q = quit"
            try:
                stream_ctx = (
                    LoopbackStream(
                        callback=session.push_float32,
                        device=device,
                        target_rate=DEFAULT_SAMPLE_RATE,
                    )
                    if loopback
                    else sd.InputStream(
                        samplerate=DEFAULT_SAMPLE_RATE,
                        channels=1,
                        dtype="float32",
                        device=device,
                        callback=audio_cb,
                    )
                )
                with (
                    stream_ctx,
                    Live(
                        Panel("[dim]Listening...[/dim]", title=f"Paragraph {paragraph_num} ({hint})"),
                        console=console,
                        refresh_per_second=4,
                        transient=True,
                    ) as live_view,
                ):
                    last_poll = time.monotonic()
                    while not stop_event.is_set():
                        now = time.monotonic()
                        if now - last_poll >= step:
                            last_poll = now
                            text, changed = session.poll_partial()
                            if changed and text:
                                display_text = text
                                if tr_service is not None and translate:
                                    try:
                                        preview_tr = tr_service.translate(
                                            text,
                                            target_lang=translate,
                                            source_lang=language or backend.spec.language or "auto",
                                            provider=translator,
                                        )
                                        if bilingual:
                                            display_text = f"[dim]{text}[/dim]\n\n{preview_tr.text}"
                                        else:
                                            display_text = preview_tr.text
                                    except (TranslationError, ValueError):
                                        pass
                                live_view.update(
                                    Panel(display_text, title=f"Paragraph {paragraph_num} ({hint})")
                                )
                        time.sleep(0.05)
            except KeyboardInterrupt:
                try:
                    finalize_and_emit()
                except KeyboardInterrupt:
                    pass
                console.print("\n[dim]Dictation stopped.[/dim]")
                break

            if cmd_state["action"] == "quit":
                finalize_and_emit()
                console.print("[dim]Dictation stopped.[/dim]")
                break
            if cmd_state["action"] == "redo":
                session.reset()
                undo_last_paragraph()
                continue

            if not finalize_and_emit():
                console.print("[dim](empty transcript, skipped)[/dim]")
    finally:
        if tr_service is not None:
            tr_service.close()


@app.command("test-translate")
def test_translate(
    text: str = typer.Option(
        "مرحباً، هذا اختبار لقياس سرعة وجودة خدمات الترجمة المجانية.",
        "--text",
        help="Sample text to translate",
    ),
    source: str = typer.Option("ar", "-s", "--source", help="Source language code"),
    target: str = typer.Option("en", "-t", "--target", help="Target language code"),
    runs: int = typer.Option(2, "-n", "--runs", min=1, max=10, help="Requests per provider (1st = cold, rest = warm avg)"),
) -> None:
    """Benchmark free translation providers (microsoft, google, bing) for speed and output."""
    service = TranslationService()
    table = Table(title=f"Translation Benchmark ({source} -> {target}, {runs} run(s) each)")
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Cold (ms)", justify="right", no_wrap=True)
    if runs > 1:
        table.add_column("Warm Avg (ms)", justify="right", no_wrap=True)
    table.add_column("Translation")

    rankings: list[tuple[float, str]] = []
    try:
        for prov_id in ("google", "microsoft", "bing"):
            console.print(f"[dim]Testing {prov_id}...[/dim]")
            timings_ms: list[float] = []
            sample_out = ""
            error_msg = ""
            for _ in range(runs):
                try:
                    res = service.translate(
                        text,
                        target_lang=target,
                        source_lang=source,
                        provider=prov_id,
                        bypass_cache=True,
                    )
                    timings_ms.append(res.elapsed_sec * 1000.0)
                    sample_out = res.text
                except TranslationError as exc:
                    error_msg = str(exc)
                    break

            if error_msg or not timings_ms:
                row = [prov_id, "[red]FAIL[/red]", "-"]
                if runs > 1:
                    row.append("-")
                row.append(error_msg or "No output")
                table.add_row(*row)
                continue

            cold_ms = timings_ms[0]
            warm_avg_ms = (
                sum(timings_ms[1:]) / len(timings_ms[1:]) if len(timings_ms) > 1 else cold_ms
            )
            rankings.append((warm_avg_ms if runs > 1 else cold_ms, prov_id))

            row = [prov_id, "[green]OK[/green]", f"{cold_ms:.0f}"]
            if runs > 1:
                row.append(f"{warm_avg_ms:.0f}")
            row.append(sample_out)
            table.add_row(*row)
    finally:
        service.close()

    console.print(table)
    if rankings:
        rankings.sort()
        best_ms, best_id = rankings[0]
        metric = "warm avg" if runs > 1 else "cold"
        console.print(
            f"[bold green]Fastest:[/bold green] [cyan]{best_id}[/cyan] ({best_ms:.0f} ms {metric}). "
            f"Use [dim]-t {target} --translator {best_id}[/dim]"
        )
    else:
        console.print("[red]No translation providers succeeded.[/red]")
        raise typer.Exit(code=1)


@app.command()
def bench(
    audio_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audio file to benchmark"),
    model_list: str = typer.Option(..., "-m", "--models", help="Comma-separated model aliases/IDs"),
    language: Optional[str] = typer.Option(None, "-l", "--language", help="Language code"),
) -> None:
    """Run the same audio file across multiple models and compare speed & output."""
    reg = ModelRegistry()
    names = [m.strip() for m in model_list.split(",") if m.strip()]

    table = Table(title=f"Benchmark: {audio_path.name}")
    table.add_column("Model", style="cyan")
    table.add_column("Elapsed")
    table.add_column("RTF")
    table.add_column("Transcript")

    for name in names:
        console.print(f"[dim]Running {name}...[/dim]")
        backend = reg.get_backend(name)
        res = backend.transcribe(audio_path, language=language)
        table.add_row(res.model, f"{res.elapsed_sec:.2f}s", f"{res.rtf:.2f}x", res.text)

    reg.unload_active()
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8787, "--port", help="Bind port"),
    preload: Optional[str] = typer.Option(None, "--preload", help="Preload a model before serving"),
    idle_unload: float = typer.Option(
        0.0,
        "--idle-unload",
        help="Unload model from VRAM after N idle minutes (0 = keep loaded)",
    ),
) -> None:
    """Start the OpenAI-compatible HTTP/WebSocket server."""
    import uvicorn

    from .server import create_app

    reg = ModelRegistry()
    if preload:
        console.print(f"[dim]Preloading {preload}...[/dim]")
        reg.get_backend(preload)

    server_ref: list[uvicorn.Server] = []

    def request_shutdown() -> None:
        if server_ref:
            server_ref[0].should_exit = True

    api = create_app(
        reg,
        idle_unload_minutes=idle_unload,
        on_shutdown=request_shutdown,
    )
    config = uvicorn.Config(api, host=host, port=port)
    server = uvicorn.Server(config)
    server_ref.append(server)

    idle_note = f" (idle unload: {idle_unload:g}m)" if idle_unload > 0 else ""
    console.print(f"[bold green]ASR server listening on http://{host}:{port}{idle_note}[/bold green]")
    server.run()


@app.command("help")
def help_cmd(
    verbose: bool = typer.Option(
        False,
        "-v",
        "--verbose",
        help="Show all commands, options, and examples",
    ),
) -> None:
    """Show basic commands and examples (use -v for full reference)."""
    if not verbose:
        table = Table(title="asr-cli Quick Reference")
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")

        basic_rows = [
            ("asr info", "Check Python, PyTorch, CUDA GPU, and default mic"),
            ("asr models", "List configured models and cache status"),
            ("asr record", "Record from mic (Enter to stop) and transcribe"),
            ("asr record --loopback", "Capture system audio (e.g. YouTube) and transcribe"),
            ("asr dictate -o output/draft.md", "Paragraph-by-paragraph dictation to Markdown"),
            ("asr dictate --live -o output/draft.md", "Live streaming dictation while speaking"),
            ("asr transcribe sample.wav", "Transcribe an audio file with default model"),
            ("asr transcribe sample.wav -m tinyasr", "Transcribe using a specific model (e.g. tinyasr)"),
            ("asr transcribe sample.wav -t en", "Transcribe and translate output to English"),
            ("asr test-translate", "Benchmark free translation providers (speed & output)"),
            ("asr use <model>", "Set the default model in models.json"),
            ("asr serve --preload cohere-nano", "Start OpenAI-compatible HTTP/WebSocket server"),
        ]
        for cmd, desc in basic_rows:
            table.add_row(cmd, desc)

        console.print(table)
        console.print('[dim]Run "asr help -v" for all commands, flags, and server endpoints.[/dim]')
        return

    sections = [
        (
            "Recording & Dictation",
            [
                (
                    "asr record [-m MODEL] [-l LANG] [--mode clean|verbatim] [-t LANG] [--translator P] [--bilingual] [--loopback] [-o WAV] [-d IDX]",
                    "Record from mic or system audio (--loopback) until Enter, then transcribe. Example: asr record --loopback -t en",
                ),
                (
                    "asr dictate [-o FILE] [-a] [--live] [--interval SEC] [--loopback] [-m MODEL] [-l LANG] [--mode MODE] [-t LANG] [--translator P] [--bilingual] [-d IDX]",
                    "Paragraph dictation (overwrites -o unless -a/--append). Keys: Enter=save, r=redo last, q=quit. Example: asr dictate --live --loopback -t en -o output/notes.md",
                ),
            ],
        ),
        (
            "Transcription, Translation & Benchmarking",
            [
                (
                    "asr transcribe FILE [-m MODEL] [-l LANG] [--mode MODE] [-t LANG] [--translator P] [--bilingual] [--json]",
                    "Transcribe an audio file. Example: asr transcribe test.wav -t en --bilingual --json",
                ),
                (
                    "asr test-translate [--text TXT] [-s ar] [-t en] [-n 2]",
                    "Benchmark free translation providers (default auto: google -> microsoft -> bing) for cold/warm latency",
                ),
                (
                    "asr bench FILE -m M1,M2,... [-l LANG]",
                    "Compare speed (RTF) and output across models. Example: asr bench test.wav -m tinyasr,cohere-nano",
                ),
            ],
        ),
        (
            "Model Management",
            [
                ("asr models", "List models in models.json and local HF cache status"),
                ("asr use MODEL", "Switch default model in models.json. Example: asr use cohere-arabic"),
                ("asr pull [MODEL]", "Pre-download weights without recording. Example: asr pull tinyasr"),
                (
                    "asr add ALIAS MODEL_ID [-b cohere|hf|faster-whisper|tinyasr] [-l LANG] [--mode MODE] [--desc TEXT]",
                    "Add/update a model alias (backend auto-detected if omitted). Also supports ad-hoc -m org/model-name",
                ),
                ("asr remove ALIAS", "Remove a model alias from models.json"),
            ],
        ),
        (
            "Environment",
            [
                ("asr info", "Show Python, PyTorch, CUDA GPU, VRAM, and default mic"),
                ("asr mics", "List microphone input devices and indices"),
            ],
        ),
    ]

    for title, rows in sections:
        table = Table(title=title)
        table.add_column("Command", style="cyan")
        table.add_column("Description & Examples")
        for cmd, desc in rows:
            table.add_row(cmd, desc)
        console.print(table)

    srv_table = Table(title="HTTP & WebSocket Server (asr serve [--host H] [--port P] [--preload M] [--idle-unload MIN])")
    srv_table.add_column("Endpoint", style="cyan", no_wrap=True)
    srv_table.add_column("Description")
    endpoints = [
        ("GET /health", "Liveness check (default_model, loaded_model)"),
        ("GET /v1/status", "Loaded model, CUDA VRAM (MB), idle seconds, active requests"),
        ("GET /v1/models", "OpenAI-compatible list of configured models"),
        ("POST /v1/models/load", "Load/switch model in memory (JSON: {\"model\": \"cohere-nano\"})"),
        ("POST /v1/models/unload", "Unload active model and free VRAM"),
        ("POST /v1/audio/transcriptions", "Multipart transcription (file, model, language, response_format, translate_to, translator)"),
        ("POST /v1/audio/translations", "OpenAI-compatible audio translation (defaults target_language=en, translator=auto)"),
        ("WS /v1/audio/stream", "Live 16kHz mono PCM16 streaming (optional translate_to, translator; translates on commit)"),
        ("POST /v1/shutdown", "Gracefully stop the server"),
    ]
    for ep, desc in endpoints:
        srv_table.add_row(ep, desc)
    console.print(srv_table)
    console.print(
        "[dim]Note: pass --no-sync to uv run if you want to skip syncing, or --extra tinyasr / --extra whisper.[/dim]"
    )
