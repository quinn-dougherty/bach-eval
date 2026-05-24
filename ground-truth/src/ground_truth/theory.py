"""Pitch, scale, key, and motivic transformations."""
from __future__ import annotations
from dataclasses import dataclass, replace
from collections.abc import Sequence

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

MAJOR = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR = (0, 2, 3, 5, 7, 8, 10)
HARMONIC_MINOR = (0, 2, 3, 5, 7, 8, 11)

CONSONANT_INTERVALS = {0, 3, 4, 7, 8, 9, 12, 15, 16, 19, 20, 21}  # unison, 3rd, P5, 6th, 8ve...
PERFECT_INTERVALS = {0, 7, 12, 19, 24}


@dataclass(frozen=True)
class Note:
    pitch: int          # MIDI pitch
    start: float        # beats
    duration: float     # beats

    def shifted(self, dt: float) -> "Note":
        return replace(self, start=self.start + dt)

    def transposed(self, semitones: int) -> "Note":
        return replace(self, pitch=self.pitch + semitones)


@dataclass(frozen=True)
class Key:
    tonic_pc: int       # pitch class 0..11
    mode: str           # "major" or "minor"

    @property
    def scale(self) -> tuple[int, ...]:
        base = MAJOR if self.mode == "major" else NATURAL_MINOR
        return tuple((self.tonic_pc + d) % 12 for d in base)

    def contains(self, pitch: int) -> bool:
        return pitch % 12 in self.scale

    def degree(self, pitch: int) -> int | None:
        pc = pitch % 12
        scale = self.scale
        return scale.index(pc) if pc in scale else None

    def name(self) -> str:
        return f"{PITCH_NAMES[self.tonic_pc]} {self.mode}"


def detect_key(notes: Sequence[Note]) -> Key:
    """Pick the major/minor key whose scale best covers the note's pitch classes."""
    counts: list[float] = [0.0] * 12
    for n in notes:
        counts[n.pitch % 12] += n.duration
    best: tuple[float, Key] | None = None
    for mode_name, scale in (("major", MAJOR), ("minor", NATURAL_MINOR)):
        for tonic in range(12):
            scale_pcs = {(tonic + d) % 12 for d in scale}
            in_key = sum(counts[pc] for pc in scale_pcs)
            # tonic bonus: presence of tonic note
            tonic_weight = counts[tonic] * 0.5
            # final note often = tonic
            final_bonus = 1.0 if notes and notes[-1].pitch % 12 == tonic else 0.0
            score = in_key + tonic_weight + final_bonus
            cand = Key(tonic, mode_name)
            if best is None or score > best[0]:
                best = (score, cand)
    assert best is not None
    return best[1]


def nearest_scale_pitch(pitch: int, key: Key) -> int:
    """Snap a pitch to the nearest in-key pitch (rounds down on ties)."""
    if key.contains(pitch):
        return pitch
    for offset in range(1, 7):
        for delta in (-offset, offset):
            if key.contains(pitch + delta):
                return pitch + delta
    return pitch


def transpose(notes: Sequence[Note], semitones: int) -> list[Note]:
    return [n.transposed(semitones) for n in notes]


def diatonic_transpose(notes: Sequence[Note], steps: int, key: Key) -> list[Note]:
    """Transpose by `steps` scale degrees within `key`."""
    scale = key.scale
    out: list[Note] = []
    for n in notes:
        pc = n.pitch % 12
        if pc in scale:
            idx = scale.index(pc)
            new_idx = idx + steps
            octave_shift, new_idx = divmod(new_idx, 7)
            new_pc = scale[new_idx]
            # Find octave preserving general direction
            base_octave = (n.pitch // 12) * 12
            new_pitch = base_octave + new_pc + 12 * octave_shift
            # Adjust if we overshot due to pc wrap
            while new_pitch - n.pitch > 7:
                new_pitch -= 12
            while n.pitch - new_pitch > 7:
                new_pitch += 12
            out.append(replace(n, pitch=new_pitch))
        else:
            out.append(n.transposed(steps * 2))  # approximate
    return out


def invert(notes: Sequence[Note], pivot: int) -> list[Note]:
    """Melodic inversion around a pivot pitch."""
    return [replace(n, pitch=2 * pivot - n.pitch) for n in notes]


def augment(notes: Sequence[Note], factor: float) -> list[Note]:
    return [replace(n, start=n.start * factor, duration=n.duration * factor) for n in notes]


def shift(notes: Sequence[Note], dt: float) -> list[Note]:
    return [n.shifted(dt) for n in notes]


def duration_of(notes: Sequence[Note]) -> float:
    return max((n.start + n.duration for n in notes), default=0.0)


def tonal_answer(subject: Sequence[Note], key: Key) -> list[Note]:
    """Real answer: subject transposed up a perfect fifth (7 semitones), snapped to dominant key."""
    answer_key = Key((key.tonic_pc + 7) % 12, key.mode)
    out = []
    for n in subject:
        raised = n.transposed(7)
        snapped = replace(raised, pitch=nearest_scale_pitch(raised.pitch, answer_key))
        out.append(snapped)
    return out
