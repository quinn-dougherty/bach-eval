from __future__ import annotations
import random
import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from ground_truth.midi_io import read_theme, write_fugue
from ground_truth.fugue import build_fugue
from ground_truth.theory import Note


app = typer.Typer(
    name="ground-truth",
    help="Algorithmic Bach-style fugue generator. Feed it a monophonic .mid theme.",
    add_completion=False,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _PROJECT_ROOT / "data"
ARTIFACTS_DIR = _PROJECT_ROOT / "artifacts"


def _synth_theme() -> list[Note]:
    """Tiny default subject if none provided: a B-A-C-H-flavoured C-minor head."""
    # C, Eb, D, B, C, F, Eb, D, C (each beat = quarter)
    pitches = [60, 63, 62, 59, 60, 65, 63, 62, 60]
    return [Note(pitch=p, start=float(i), duration=1.0) for i, p in enumerate(pitches)]


@app.command()
def generate(
    theme: Annotated[
        Path | None,
        typer.Option("--theme", "-t", help="Path to a monophonic .mid subject. Defaults to data/theme.mid if present; otherwise a built-in C-minor theme."),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output .mid path. Defaults to artifacts/fugue.mid."),
    ] = ARTIFACTS_DIR / "fugue.mid",
    seed: Annotated[
        int | None,
        typer.Option("--seed", "-s", help="RNG seed for reproducible runs."),
    ] = None,
    tempo: Annotated[
        int,
        typer.Option("--tempo", help="Quarter-note BPM."),
    ] = 92,
) -> None:
    """Generate a 4-voice fugue from a subject."""
    rng = random.Random(seed)

    if theme is None:
        default_theme = DATA_DIR / "theme.mid"
        if default_theme.is_file():
            theme = default_theme

    if theme is None:
        subject = _synth_theme()
        typer.echo("Using built-in C-minor theme (no data/theme.mid found).")
    else:
        subject = read_theme(theme)
        if not subject:
            raise typer.BadParameter(f"No notes found in {theme}")
        typer.echo(f"Loaded {len(subject)} subject notes from {theme}.")

    voices, key = build_fugue(subject, rng)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_fugue(out, voices, tempo_bpm=tempo)

    note_counts = ", ".join(f"{name}={len(v)}" for name, v in zip(("S", "A", "T", "B"), voices))
    typer.echo(f"Key detected: {key.name()}")
    typer.echo(f"Notes per voice: {note_counts}")
    typer.echo(f"Wrote {out}")


DEFAULT_SOUNDFONTS = [
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
]


def _find_soundfont() -> str | None:
    for p in DEFAULT_SOUNDFONTS:
        if Path(p).is_file():
            return p
    return None


@app.command()
def play(
    midi: Annotated[
        Path,
        typer.Argument(help="MIDI file to play."),
    ] = ARTIFACTS_DIR / "fugue.mid",
    soundfont: Annotated[
        Path | None,
        typer.Option("--sf2", help="Soundfont path. Auto-detects FluidR3 if omitted."),
    ] = None,
    render: Annotated[
        Path | None,
        typer.Option("--render", help="Instead of playing live, render to this .wav file."),
    ] = None,
) -> None:
    """Play a generated fugue via fluidsynth (or timidity as fallback)."""
    if not midi.is_file():
        raise typer.BadParameter(f"{midi} not found. Run `ground-truth generate` first.")

    sf2 = str(soundfont) if soundfont else _find_soundfont()

    if shutil.which("fluidsynth"):
        if not sf2:
            raise typer.BadParameter("No soundfont found; pass --sf2.")
        if render is not None:
            render.parent.mkdir(parents=True, exist_ok=True)
            typer.echo(f"Rendering {midi} -> {render}")
            subprocess.run(["fluidsynth", "-ni", "-F", str(render), sf2, str(midi)], check=True)
        else:
            typer.echo(f"Playing {midi} (Ctrl-C to stop)")
            subprocess.run(["fluidsynth", "-i", sf2, str(midi)], check=True)
    elif shutil.which("timidity"):
        if render is not None:
            render.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["timidity", "-Ow", "-o", str(render), str(midi)], check=True)
        else:
            subprocess.run(["timidity", str(midi)], check=True)
    else:
        raise typer.BadParameter("Neither fluidsynth nor timidity is installed.")


def main() -> None:
    app()
