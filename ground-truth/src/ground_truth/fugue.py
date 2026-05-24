"""Assemble a 4-voice fugue from a subject.

Structure:
  - Exposition: 4 entries S-A-T-B (order randomised among standard patterns),
    alternating Subject (I) and Answer (V).
  - Episode 1: free imitative sequence built from the head of the subject.
  - Middle entries: subject in vi (relative) and IV (subdominant).
  - Episode 2: sequence returning to I.
  - Final entry in I with all voices, optional stretto, and a pedal cadence.
"""
from __future__ import annotations
import random
from dataclasses import replace
from collections.abc import Sequence

from ground_truth.theory import (
    Note, Key, diatonic_transpose, shift, duration_of, tonal_answer,
)
from ground_truth.counterpoint import (
    VOICE_RANGES, generate_counter_voice,
)

VOICE_ORDER = ("bass", "tenor", "alto", "soprano")


def _fit_to_range(notes: Sequence[Note], voice: str) -> list[Note]:
    if not notes:
        return []
    low, high = VOICE_RANGES[voice]
    out = [replace(n) for n in notes]
    while max(n.pitch for n in out) > high:
        out = [replace(n, pitch=n.pitch - 12) for n in out]
    while min(n.pitch for n in out) < low:
        out = [replace(n, pitch=n.pitch + 12) for n in out]
    return out


def _head(subject: Sequence[Note], beats: float) -> list[Note]:
    out: list[Note] = []
    for n in subject:
        if n.start >= beats:
            break
        out.append(n)
    return out


def build_fugue(subject: Sequence[Note], rng: random.Random) -> tuple[list[list[Note]], Key]:
    """Return (voices, key). voices is a list of length 4 in order S, A, T, B."""
    from ground_truth.theory import detect_key

    if not subject:
        raise ValueError("empty subject")

    key = detect_key(subject)
    subj_dur = duration_of(subject)

    # Normalise subject so it starts at 0
    s0 = list(shift(subject, -subject[0].start))

    # Build the four entries in order: SUBJECT, ANSWER, SUBJECT, ANSWER
    # Common Bach entry order is alternating tonic/dominant. Voice order:
    # randomly choose between (alto, soprano, tenor, bass) and (tenor, alto, bass, soprano).
    entry_orders = [
        ("alto", "soprano", "tenor", "bass"),
        ("tenor", "alto", "soprano", "bass"),
        ("soprano", "alto", "tenor", "bass"),
    ]
    entry_voices = rng.choice(entry_orders)

    # voices: dict voice_name -> list[Note]
    out: dict[str, list[Note]] = {v: [] for v in VOICE_ORDER}

    t = 0.0
    answer = tonal_answer(s0, key)

    # --- EXPOSITION ---
    for i, vname in enumerate(entry_voices):
        is_answer = (i % 2 == 1)
        line = answer if is_answer else s0
        line = _fit_to_range(line, vname)
        line = shift(line, t)
        out[vname].extend(line)

        # All previously-entered voices play counterpoint against this entry.
        # One of them — typically the most-recently-entered — plays the florid
        # countersubject (subdivided, with passing tones and suspensions).
        already_in = entry_voices[:i]
        grid = [(n.start, n.duration) for n in line]
        florid_v = already_in[-1] if already_in else None
        for j, prev_v in enumerate(already_in):
            against = [line] + [out[w] for k, w in enumerate(already_in) if k != j]
            cp = generate_counter_voice(
                against, key, prev_v, rng,
                grid=grid, florid=(prev_v == florid_v),
            )
            out[prev_v].extend(cp)

        t += subj_dur

    # --- EPISODE 1: imitative sequence on subject head ---
    head = _head(s0, beats=min(subj_dur * 0.4, 2.0))
    if head:
        # Two short sequential statements, each transposed down a step
        for seq_i in range(2):
            offset = -2 * (seq_i + 1)  # down by scale steps each iteration
            for voice_i, vname in enumerate(VOICE_ORDER):
                fragment = list(diatonic_transpose(head, offset - voice_i, key))
                fragment = _fit_to_range(fragment, vname)
                start_off = t + seq_i * duration_of(head) * 1.2 + voice_i * 0.25
                fragment = shift(fragment, start_off - (fragment[0].start if fragment else 0))
                out[vname].extend(fragment)
        t += duration_of(head) * 2.4 + 1.0

    # --- MIDDLE ENTRIES ---
    # vi (relative minor / major) -- transpose subject diatonically by 5 steps
    # IV (subdominant) -- transpose by 3 steps
    for offset in (5, 3):
        vname = rng.choice(VOICE_ORDER)
        line = diatonic_transpose(s0, offset, key)
        line = _fit_to_range(line, vname)
        line = shift(line, t)
        out[vname].extend(line)
        grid = [(n.start, n.duration) for n in line]
        florid_pick = rng.choice([v for v in VOICE_ORDER if v != vname])
        for other in VOICE_ORDER:
            if other == vname:
                continue
            against = [line] + [out[w] for w in VOICE_ORDER if w != other and w != vname]
            cp = generate_counter_voice(
                against, key, other, rng,
                grid=grid, florid=(other == florid_pick),
            )
            out[other].extend(cp)
        t += subj_dur + 0.5

    # --- EPISODE 2: short sequence returning to tonic ---
    if head:
        for voice_i, vname in enumerate(VOICE_ORDER):
            fragment = list(diatonic_transpose(head, -voice_i, key))
            fragment = _fit_to_range(fragment, vname)
            start_off = t + voice_i * 0.5
            fragment = shift(fragment, start_off - (fragment[0].start if fragment else 0))
            out[vname].extend(fragment)
        t += duration_of(head) + 2.0

    # --- FINAL ENTRY in tonic (often with stretto: bass + soprano overlap) ---
    final_v = "soprano"
    line = _fit_to_range(s0, final_v)
    line = shift(line, t)
    out[final_v].extend(line)

    # Optional stretto: bass enters half-subject-length later with the answer
    if rng.random() < 0.7:
        bass_line = _fit_to_range(s0, "bass")
        bass_line = shift(bass_line, t + subj_dur * 0.5)
        out["bass"].extend(bass_line)

    grid = [(n.start, n.duration) for n in line]
    florid_pick = rng.choice(("alto", "tenor"))
    for other in ("alto", "tenor"):
        against = [line] + [out[w] for w in VOICE_ORDER if w != other]
        cp = generate_counter_voice(
            against, key, other, rng,
            grid=grid, florid=(other == florid_pick),
        )
        out[other].extend(cp)

    t += subj_dur + 0.5

    # --- CODA: pedal point on tonic in bass; upper voices cadence ---
    tonic_bass = 36 + key.tonic_pc
    while tonic_bass < VOICE_RANGES["bass"][0]:
        tonic_bass += 12
    pedal_dur = 4.0
    out["bass"].append(Note(pitch=tonic_bass, start=t, duration=pedal_dur))

    cadence_grid = [(t + i * 1.0, 1.0) for i in range(4)]
    for vname in ("soprano", "alto", "tenor"):
        against = [out["bass"]] + [out[w] for w in ("soprano", "alto", "tenor") if w != vname]
        cp = generate_counter_voice(against, key, vname, rng, grid=cadence_grid)
        out[vname].extend(cp)

    # Final tonic chord, half note
    t_final = t + pedal_dur
    final_chord_voices = {
        "soprano": tonic_bass + 24 + (4 if key.mode == "major" else 3),  # 3rd up two octaves
        "alto":    tonic_bass + 19,  # 5th
        "tenor":   tonic_bass + 12,  # octave
        "bass":    tonic_bass,
    }
    for v, p in final_chord_voices.items():
        p = max(VOICE_RANGES[v][0], min(VOICE_RANGES[v][1], p))
        out[v].append(Note(pitch=p, start=t_final, duration=2.0))

    # Sort each voice and merge overlaps lazily (truncate previous note if a new one starts before it ends)
    voices_in_order = [out[v] for v in ("soprano", "alto", "tenor", "bass")]
    for v in voices_in_order:
        v.sort(key=lambda n: (n.start, n.pitch))
    for v in voices_in_order:
        for i in range(len(v) - 1):
            cur, nxt = v[i], v[i + 1]
            if cur.start + cur.duration > nxt.start:
                v[i] = replace(cur, duration=max(nxt.start - cur.start, 0.05))

    return voices_in_order, key
