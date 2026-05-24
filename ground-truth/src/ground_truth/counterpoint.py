"""Generate a counter-line against one or more existing voices.

Two modes:
  * First species (default): note-against-note. Each cell scored on consonance,
    smoothness, and avoidance of parallel perfects.
  * Florid: cells subdivide into 2 or 4. Strong subdivisions require consonance
    with the sounding voices; weak subdivisions favour step-wise motion from
    the previous counter-note (passing/neighbour tones), allowing dissonance.
    Occasional suspensions: the previous tone is held across the cell boundary
    into a dissonance, then resolves down by step.

`random.choices` over rule-weighted candidates is where 'judgment' lives.
"""
from __future__ import annotations
import random
from collections.abc import Sequence
from dataclasses import replace

from ground_truth.theory import (
    Note,
    Key,
    PERFECT_INTERVALS,
    nearest_scale_pitch,
)


VOICE_RANGES = {
    "bass":    (36, 60),
    "tenor":   (48, 67),
    "alto":    (55, 74),
    "soprano": (60, 81),
}

_DISSONANT_PCS = {1, 2, 6, 10, 11}


def _sounding_at(voices: Sequence[Sequence[Note]], t: float) -> list[int]:
    out: list[int] = []
    for v in voices:
        for n in v:
            if n.start <= t < n.start + n.duration - 1e-6:
                out.append(n.pitch)
                break
    return out


def _interval_class(a: int, b: int) -> int:
    return abs(a - b)


def _is_parallel_perfect(prev_cv: int, cv: int, prev_others: list[int], others: list[int]) -> bool:
    for p_o, o in zip(prev_others, others):
        if _interval_class(prev_cv, p_o) in PERFECT_INTERVALS and prev_cv != p_o:
            if _interval_class(cv, o) == _interval_class(prev_cv, p_o):
                if (cv - o) * (prev_cv - p_o) > 0:
                    return True
    return False


def _candidates(low: int, high: int, key: Key) -> list[int]:
    return [p for p in range(low, high + 1) if key.contains(p)]


def _score_strong(
    p: int,
    others: list[int],
    prev_pitch: int | None,
    prev_others: list[int],
    voice_name: str,
) -> float:
    w = 1.0
    for o in others:
        iv = _interval_class(p, o) % 12
        if iv == 0 and p != o:
            w *= 1.4
        elif iv in (3, 4, 8, 9):
            w *= 3.0
        elif iv == 5:
            w *= 0.4
        elif iv == 7:
            w *= 1.2
        elif iv in _DISSONANT_PCS:
            w *= 0.05
        if p == o:
            w *= 0.3
    if prev_pitch is not None:
        leap = abs(p - prev_pitch)
        if leap == 0:
            w *= 0.5
        elif leap <= 2:
            w *= 2.5
        elif leap <= 4:
            w *= 1.5
        elif leap <= 7:
            w *= 0.8
        elif leap <= 12:
            w *= 0.2
        else:
            w *= 0.02
        if _is_parallel_perfect(prev_pitch, p, prev_others, others):
            w *= 0.005
    if others and voice_name in ("bass", "tenor"):
        if p > min(others):
            w *= 0.4
    if others and voice_name == "soprano":
        if p < max(others):
            w *= 0.4
    return w


def _score_passing(p: int, prev_pitch: int, others: list[int]) -> float:
    """Weak-subdivision score: strongly favour step-wise motion from prev_pitch.
    Consonance with sounding voices is preferred but not required (passing tones
    may pass through a 2nd or 7th as long as they arrive by step and leave by step).
    """
    step = abs(p - prev_pitch)
    if step == 0:
        return 0.2  # repeat
    if step == 1 or step == 2:
        base = 5.0  # diatonic step — passing/neighbour
    elif step <= 4:
        base = 1.0
    elif step <= 7:
        base = 0.3
    else:
        base = 0.05
    # Mild bonus for consonance with sounding voices, but not required
    for o in others:
        iv = _interval_class(p, o) % 12
        if iv in (3, 4, 8, 9):
            base *= 1.5
        elif iv in _DISSONANT_PCS:
            base *= 0.7
    return base


def _pick(pool: list[int], weights: list[float], rng: random.Random) -> int:
    total = sum(weights)
    if total <= 0:
        return rng.choice(pool)
    return rng.choices(pool, weights=weights, k=1)[0]


def _subdivision_count(dur: float, florid: bool) -> int:
    if not florid:
        return 1
    if dur >= 2.0:
        return 4
    if dur >= 0.75:
        return 2
    return 1


def generate_counter_voice(
    against: Sequence[Sequence[Note]],
    key: Key,
    voice_name: str,
    rng: random.Random,
    grid: Sequence[tuple[float, float]] | None = None,
    florid: bool = False,
    suspension_prob: float = 0.22,
) -> list[Note]:
    """Generate a counter-line in `voice_name`'s tessitura.

    `against` is the list of existing voices (lead = first). `grid` (start, dur)
    cells default to the lead's note rhythm. When `florid=True`, each cell may
    subdivide into 2 or 4 with passing tones and optional suspensions.
    """
    if not against:
        return []
    lead = list(against[0])
    if grid is None:
        grid = [(n.start, n.duration) for n in lead]

    low, high = VOICE_RANGES[voice_name]
    pool = _candidates(low, high, key)
    if not pool:
        return []

    notes: list[Note] = []
    prev_pitch: int | None = None
    prev_others: list[int] = []

    for cell_idx, (start, dur) in enumerate(grid):
        n_sub = _subdivision_count(dur, florid)
        sub_dur = dur / n_sub
        strong_others = _sounding_at(against, start + 1e-6) or _sounding_at(against, start)

        # --- Suspension at strong beat ---
        if (
            florid
            and n_sub >= 2
            and cell_idx > 0
            and prev_pitch is not None
            and rng.random() < suspension_prob
        ):
            dissonant_now = any(
                _interval_class(prev_pitch, o) % 12 in _DISSONANT_PCS
                for o in strong_others
            )
            if dissonant_now:
                # Hold prev_pitch across the cell boundary, then resolve down by step.
                hold_dur = sub_dur
                notes.append(Note(prev_pitch, start, hold_dur))
                resolution = nearest_scale_pitch(prev_pitch - 1, key)
                if resolution >= prev_pitch:
                    resolution = nearest_scale_pitch(prev_pitch - 2, key)
                # Fill the rest of the cell with the resolution (and any further weak subdivs)
                for i in range(1, n_sub):
                    notes.append(Note(resolution, start + i * sub_dur, sub_dur))
                prev_pitch = resolution
                prev_others = strong_others
                continue

        # --- Normal strong-beat pick ---
        strong_weights = [
            _score_strong(p, strong_others, prev_pitch, prev_others, voice_name)
            for p in pool
        ]
        strong_pitch = _pick(pool, strong_weights, rng)
        notes.append(Note(strong_pitch, start, sub_dur))
        last_pitch = strong_pitch

        # --- Weak subdivisions: passing/neighbour tones ---
        for i in range(1, n_sub):
            sub_start = start + i * sub_dur
            others = _sounding_at(against, sub_start + 1e-6) or strong_others
            # Restrict pool to a neighbourhood for cheaper passing-tone search
            local_pool = [p for p in pool if abs(p - last_pitch) <= 4]
            if not local_pool:
                local_pool = pool
            weights = [_score_passing(p, last_pitch, others) for p in local_pool]
            pitch = _pick(local_pool, weights, rng)
            notes.append(Note(pitch, sub_start, sub_dur))
            last_pitch = pitch

        prev_pitch = last_pitch
        prev_others = strong_others

    return notes


def generate_episode(
    motif: Sequence[Note],
    voices_order: Sequence[str],
    key: Key,
    rng: random.Random,
) -> list[list[Note]]:
    """Sequential imitation: each voice enters one bar apart with the motif,
    transposed by a different scale step.
    """
    from ground_truth.theory import diatonic_transpose, shift, duration_of

    voices: list[list[Note]] = [[] for _ in voices_order]
    motif_dur = duration_of(motif)
    step_offsets = [0, -2, -4, -6][: len(voices_order)]
    rng.shuffle(step_offsets)

    for i, (vname, step) in enumerate(zip(voices_order, step_offsets)):
        low, high = VOICE_RANGES[vname]
        m = list(diatonic_transpose(motif, step, key))
        while m and max(n.pitch for n in m) > high:
            m = [replace(n, pitch=n.pitch - 12) for n in m]
        while m and min(n.pitch for n in m) < low:
            m = [replace(n, pitch=n.pitch + 12) for n in m]
        m = shift(m, i * motif_dur * 0.5)
        voices[i].extend(m)
    return voices
