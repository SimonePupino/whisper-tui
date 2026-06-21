#!/usr/bin/env python3
"""
whisper-tui: a Textual TUI for OpenAI Whisper transcription.
"""

import os
import io
import asyncio
import functools
import contextlib
from datetime import datetime
from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import (
    Header, Footer, Button, Input, Select,
    Checkbox, Static, RichLog,
)
from textual.containers import Container, Horizontal, Vertical

import whisper

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

MODELS = [
    ("tiny",           "tiny"),
    ("base",           "base"),
    ("small",          "small"),
    ("medium",         "medium"),
    ("large",          "large"),
    ("large-v1",       "large-v1"),
    ("large-v2",       "large-v2"),
    ("large-v3",       "large-v3"),
    ("large-v3-turbo", "large-v3-turbo"),
]

LANGUAGES = [
    ("auto", ""),
    ("it",   "it"),
    ("en",   "en"),
    ("es",   "es"),
    ("fr",   "fr"),
]

AUDIO_EXTS = (".mp3", ".wav")
WHISPER_CACHE = Path.home() / ".cache" / "whisper"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_files(folder: str, exts: tuple) -> list[tuple[str, str]]:
    if not os.path.exists(folder):
        return []
    return [(f, f) for f in sorted(os.listdir(folder)) if f.endswith(exts)]


def get_audios(folder: str) -> list[tuple[str, str]]:
    return get_files(folder, AUDIO_EXTS)


def model_is_cached(model_name: str) -> bool:
    return (WHISPER_CACHE / f"{model_name}.pt").exists()


class StderrSink(io.TextIOBase):
    """File-like that splits writes on \\n / \\r and forwards each
    complete line to a callback. Used to capture tqdm's progress bars
    and route them into Textual's RichLog."""

    def __init__(self, on_line):
        self._on_line = on_line
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while self._buf and ("\n" in self._buf or "\r" in self._buf):
            i_n = self._buf.find("\n")
            i_r = self._buf.find("\r")
            if i_n == -1:
                idx, sep = i_r, "\r"
            elif i_r == -1:
                idx, sep = i_n, "\n"
            elif i_r < i_n:
                idx, sep = i_r, "\r"
            else:
                idx, sep = i_n, "\n"
            line = self._buf[:idx].strip()
            self._buf = self._buf[idx + 1:]
            if line:
                self._on_line(line)
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            self._on_line(self._buf.strip())
            self._buf = ""


def _format_srt_segment(seg: dict) -> str:
    def fmt(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = int(t % 60)
        ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    return (
        f"{seg['id'] + 1}\n"
        f"{fmt(seg['start'])} --> {fmt(seg['end'])}\n"
        f"{seg['text'].strip()}\n\n"
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

class WhisperTUI(App):

    CSS = """
    Screen {
        layout: vertical;
    }

    /* The whole top section (header + form + buttons) takes its
       natural height, then the log fills the rest of the screen. */
    #controls {
        height: 35%;
        padding: 1 2;
    }

    #form {
        height: auto;
    }

    #settings, #flags {
        height: auto;
        margin-top: 1;
    }

    #actions {
        height: 3;
        margin-top: 1;
        align-vertical: middle;
    }

    #actions Button {
        margin: 0 1;
        min-width: 14;
        height: 3;
    }

    Vertical > Static {
        color: $accent;
        height: 1;
    }

    /* Log is the dominant element: it gets 70% of the screen
       height and is at least 18 lines tall. */
    #output {
        height: 65%;
        min-height: 18;
        border: solid green;
        margin: 1 2;
        padding: 0 1;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit",  "Quit"),
        ("ctrl+r", "start", "Run"),
        ("ctrl+x", "stop",  "Stop"),
    ]

    # ----------------------------------------------------------------- compose

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Vertical(id="controls"):
            with Container(id="form"):
                yield Static("Model")
                self.model = Select(MODELS, value="large-v3-turbo",
                                    id="model", allow_blank=False)
                yield self.model

                yield Static("Audio file")
                self.audio = Select(
                    get_audios(SAMPLES_DIR) or [("— no samples found —", "")],
                    id="audio", allow_blank=True,
                )
                yield self.audio

                with Horizontal(id="settings"):
                    with Vertical():
                        yield Static("Language")
                        self.lang = Select(LANGUAGES, value="it", id="lang",
                                           allow_blank=False)
                        yield self.lang
                    with Vertical():
                        yield Static("Threads")
                        self.threads = Input(value="4", id="threads",
                                             placeholder="Threads",
                                             restrict=r"[0-9]*")
                        yield self.threads
                    with Vertical():
                        yield Static("Beam")
                        self.beam = Input(value="5", id="beam",
                                          placeholder="Beam",
                                          restrict=r"[0-9]*")
                        yield self.beam
                    with Vertical():
                        yield Static("Best of")
                        self.bestof = Input(value="5", id="bestof",
                                            placeholder="Best Of",
                                            restrict=r"[0-9]*")
                        yield self.bestof

                with Horizontal(id="flags"):
                    self.translate = Checkbox("Translate → EN")
                    yield self.translate
                    self.vad_filter = Checkbox("VAD filter", value=True)
                    yield self.vad_filter
                    self.gpu = Checkbox("Use GPU", value=False)
                    yield self.gpu
                    self.txt = Checkbox("TXT output", value=True)
                    yield self.txt
                    self.srt = Checkbox("SRT output")
                    yield self.srt

                with Horizontal(id="actions"):
                    yield Button("Start ▶", id="run", variant="success")
                    yield Button("Stop ■", id="stop", variant="error")

        # Log is a sibling of #controls, so it gets all leftover space
        self.output = RichLog(
            id="output", highlight=True, markup=True,
            wrap=True, auto_scroll=True,
        )
        yield self.output

        yield Footer()

    # ------------------------------------------------------------------ utils

    def _log(self, msg: str) -> None:
        self.output.write(msg)

    def build_options(self) -> dict:
        lang = self.lang.value or None
        return {
            "language":  lang,
            "task":      "translate" if self.translate.value else "transcribe",
            "beam_size": int(self.beam.value or 5),
            "best_of":   int(self.bestof.value or 5),
        }

    # ---------------------------------------------------------------- actions

    async def action_start(self) -> None:
        await self._start_run()

    async def action_stop(self) -> None:
        await self._stop_run()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run":
            await self._start_run()
        elif event.button.id == "stop":
            await self._stop_run()

    # ------------------------------------------------------------------- run

    async def _start_run(self) -> None:
        if hasattr(self, "run_task") and not self.run_task.done():
            self._log("[yellow]A job is already running. Stop it first.[/yellow]")
            return

        model_name = self.model.value
        audio = self.audio.value

        if audio is Select.BLANK or audio is Select.NULL or not audio:
            self._log("⚠ [bold yellow]Select an audio file first.[/bold yellow]")
            return

        audio_path = os.path.join(SAMPLES_DIR, str(audio))
        if not os.path.exists(audio_path):
            self._log(f"[bold red]Audio file not found:[/bold red] {audio_path}")
            return

        options = self.build_options()

        self._log(
            f"[bold green]▶ Starting:[/bold green] "
            f"model={model_name}  audio={os.path.basename(audio_path)}  "
            f"lang={options['language'] or 'auto'}  task={options['task']}"
        )

        self.run_task = asyncio.create_task(
            self._transcribe(model_name, audio_path, options)
        )

    async def _stop_run(self) -> None:
        if hasattr(self, "run_task") and not self.run_task.done():
            self.run_task.cancel()
            self._log("[bold red]■ Cancelling…[/bold red]")
        else:
            self._log("[dim]No job to cancel.[/dim]")

    # ------------------------------------------------------- transcription

    async def _transcribe(self, model_name: str, audio_path: str,
                          options: dict) -> None:
        loop = asyncio.get_running_loop()

        def emit(line: str) -> None:
            self.call_from_thread(self.output.write, f"[dim]{line}[/dim]")

        sink = StderrSink(emit)

        try:
            device = "cuda" if self.gpu.value else "cpu"
            self._log(f"[dim]Device: {device}[/dim]")

            cached = model_is_cached(model_name)
            if cached:
                size_mb = (
                    (WHISPER_CACHE / f"{model_name}.pt")
                    .stat().st_size / (1024 * 1024)
                )
                self._log(
                    f"[dim]Model '{model_name}' in cache "
                    f"({size_mb:.0f} MB).[/dim]"
                )
            else:
                self._log(
                    f"[yellow]Model '{model_name}' not in cache — "
                    f"downloading now (this can take a few minutes)…[/yellow]"
                )

            self._log(f"[bold]Loading '{model_name}' on {device}…[/bold]")

            with contextlib.redirect_stderr(sink):
                model = await loop.run_in_executor(
                    None,
                    functools.partial(whisper.load_model,
                                      model_name, device=device),
                )
            sink.flush()
            self._log("[green]✓ Model loaded.[/green]")

            self._log(f"[bold]Transcribing[/bold] {os.path.basename(audio_path)}…")

            with contextlib.redirect_stderr(sink):
                result = await loop.run_in_executor(
                    None,
                    lambda: model.transcribe(audio_path, **options),
                )
            sink.flush()

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = os.path.splitext(os.path.basename(audio_path))[0]
            base_out = os.path.join(OUTPUTS_DIR, f"{stem}_{timestamp}")

            if self.txt.value:
                txt_path = base_out + ".txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(result["text"].strip() + "\n")
                self._log(f"[green]Saved:[/green] {txt_path}")

            if self.srt.value:
                srt_path = base_out + ".srt"
                with open(srt_path, "w", encoding="utf-8") as f:
                    for seg in result["segments"]:
                        f.write(_format_srt_segment(seg))
                self._log(f"[green]Saved:[/green] {srt_path}")

            self._log("[bold green]✓ Done[/bold green]")
            self._log("")
            self._log("[bold]Transcript:[/bold]")
            self._log(result["text"].strip())

        except asyncio.CancelledError:
            self._log("[red]Task cancelled.[/red]")
            raise
        except Exception as e:  # noqa: BLE001
            self._log(f"[bold red]Error:[/bold red] {e!r}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = WhisperTUI()
    app.run()
