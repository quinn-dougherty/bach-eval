"""Read a monophonic theme from .mid; write multi-voice fugue to .mid."""
from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path
import mido

from ground_truth.theory import Note

TICKS_PER_BEAT = 480


def read_theme(path: Path) -> list[Note]:
    """Flatten all tracks; keep note_on/note_off pairs; treat overlapping notes as monophonic by start order."""
    mid = mido.MidiFile(str(path))
    tpb = mid.ticks_per_beat or TICKS_PER_BEAT

    events: list[tuple[int, int, int]] = []  # (abs_tick, pitch, velocity)
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                events.append((t, msg.note, msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                events.append((t, msg.note, 0))
    events.sort(key=lambda e: (e[0], 0 if e[2] == 0 else 1))

    open_notes: dict[int, int] = {}  # pitch -> start_tick
    notes: list[Note] = []
    for tick, pitch, vel in events:
        if vel > 0:
            open_notes[pitch] = tick
        else:
            start = open_notes.pop(pitch, None)
            if start is None:
                continue
            notes.append(Note(
                pitch=pitch,
                start=start / tpb,
                duration=max((tick - start) / tpb, 0.125),
            ))
    notes.sort(key=lambda n: (n.start, n.pitch))

    # Normalize so first note starts at beat 0
    if notes:
        t0 = notes[0].start
        notes = [Note(n.pitch, n.start - t0, n.duration) for n in notes]
    return notes


def write_fugue(path: Path, voices: Sequence[Sequence[Note]], tempo_bpm: int = 92) -> None:
    """Write each voice to its own track."""
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    tempo = mido.bpm2tempo(tempo_bpm)

    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)

    # Standard SATB-ish program numbers (harpsichord-ish: 6 = Harpsichord)
    program = 6
    for vi, voice in enumerate(voices):
        track = mido.MidiTrack()
        track.append(mido.Message("program_change", program=program, channel=vi, time=0))
        msgs: list[tuple[int, mido.Message]] = []
        for n in voice:
            on = int(round(n.start * TICKS_PER_BEAT))
            off = int(round((n.start + n.duration) * TICKS_PER_BEAT))
            if off <= on:
                off = on + 1
            msgs.append((on, mido.Message("note_on", note=int(n.pitch), velocity=78, channel=vi)))
            msgs.append((off, mido.Message("note_off", note=int(n.pitch), velocity=0, channel=vi)))
        msgs.sort(key=lambda m: (m[0], 0 if m[1].type == "note_off" else 1))

        last = 0
        for abs_tick, msg in msgs:
            delta = max(abs_tick - last, 0)
            msg.time = delta
            track.append(msg)
            last = abs_tick
        track.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(track)

    mid.save(str(path))
