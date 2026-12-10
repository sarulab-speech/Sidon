"""Shared pieces of the single-speaker pipelines: levels, speech runs, speech units and the rendering of one track.

Everything here works on mono 24 kHz float32 audio and has no command line. The speech measure is an energy
detector relative to the track: 10 ms frames above max(95th percentile - 30 dB, -55 dBFS).

* active_level / level_capped: scale an utterance to an active level of -26 dBFS (peak at most 0.99);
* speech_runs: runs of speech, merged across gaps under 0.3 s, at least 0.15 s long, padded by 0.1 s;
* compress_pauses, split_long, unitize: turn one speaker's joined utterances into speech units;
* Side, render_track: a speaker's units taken in order from a random start, and the track a plan makes of them;
* target_speech_seconds / target_speech_runs: the speech in a finished 24 kHz target (PyTorch), which decides
  whether a sample is kept;
* piece_weights, capped, add_member: the mixture gain, the peak cap and tar members with a fixed header.

  from single import units   (with scripts/mtsidon/data and scripts/dialoguesidon2/data on sys.path)
"""

from __future__ import annotations

import io
import random
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "dialoguesidon2" / "data"))
from sim import base as sc  # noqa: E402  (frame_db, raw_runs, draw: the helpers of the simulated conversations)

SR = sc.SR  # 24 kHz: the rate of the indexes, the plans and the samples
SOURCE_SR = 48_000  # the degradations run at 48 kHz
WINDOW_S = 120  # a record: one degraded track of this length
PIECE = 30 * SR  # a sample: a quarter of a record
LEVEL_DBFS = -26.0
MERGE_S = 0.3
MIN_RUN_S = 0.15
PAD_S = 0.1
FADE_S = 0.05
MEMBERS = ("targets.flac", "mixture.flac", "meta.json")  # of every sample


# ---- levels and speech runs ------------------------------------------------------------------------------------

def active_level(x: np.ndarray) -> np.ndarray:
    """x scaled so that its 10 ms frames above max(p95 - 30 dB, -55 dBFS) average LEVEL_DBFS."""
    hop = SR // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    if not len(frames):
        return x.astype(np.float32)
    db = 10 * np.log10((frames.astype(np.float64) ** 2).mean(1) + 1e-12)
    keep = db > max(np.percentile(db, 95) - 30, -55)
    level = 10 * np.log10((frames[keep].astype(np.float64) ** 2).mean() + 1e-12) if keep.any() else LEVEL_DBFS
    return (x * 10 ** ((LEVEL_DBFS - level) / 20)).astype(np.float32)


def level_capped(x: np.ndarray) -> np.ndarray:
    """active_level, then scaled down when the peak would pass 0.99."""
    y = active_level(x)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    return y * (0.99 / peak) if peak > 0.99 else y


def speech_runs(x: np.ndarray) -> np.ndarray:
    """(n, 2) sample runs [start, end) of speech in a 24 kHz track. The threshold is relative to the track, since a
    fixed one would not suit corpora with different noise floors."""
    db = sc.frame_db(x.astype(np.float32))
    if not len(db):
        return np.zeros((0, 2), np.int64)
    threshold = max(float(np.percentile(db, 95)) - 30.0, -55.0)
    runs = sc.raw_runs(db > threshold, int(round(MERGE_S * sc.FPS)))
    runs = runs[(runs[:, 1] - runs[:, 0]) >= int(round(MIN_RUN_S * sc.FPS))]
    pad = int(round(PAD_S * sc.FPS))
    runs = np.stack([np.maximum(runs[:, 0] - pad, 0), np.minimum(runs[:, 1] + pad, len(db))], 1) if len(runs) else runs
    return runs.astype(np.int64).reshape(-1, 2) * sc.HOP


# ---- one speaker's speech as units -----------------------------------------------------------------------------

def split_long(x: np.ndarray, a: int, b: int, cap_s: float) -> list[tuple[int, int]]:
    """[a, b) split at its quietest 100 ms (at least min(3 s, cap / 3) from either end) until every piece is at most
    cap_s. With a short cap the cuts fall between words, where the speech dips."""
    if b - a <= cap_s * SR:
        return [(a, b)]
    hop = SR // 100
    frames = x[a: a + (b - a) // hop * hop].reshape(-1, hop).astype(np.float64)
    energy = np.convolve((frames ** 2).mean(1), np.ones(10) / 10, mode="same")
    margin = int(min(3.0, cap_s / 3) * 100)
    lo, hi = margin, len(energy) - margin
    cut = a + (lo + int(np.argmin(energy[lo:hi]))) * hop
    return split_long(x, a, cut, cap_s) + split_long(x, cut, b, cap_s)


def compress_pauses(x: np.ndarray, max_pause_s: float, rng: np.random.Generator) -> np.ndarray:
    """The silences inside an utterance (10 ms frames at or below speech_runs's threshold, not touching either end)
    that are longer than max_pause_s, shortened to uniform(0.5, 1) * max_pause_s by removing their middle. Read
    speech then gets the denser timing of conversation; the utterance's edges are kept."""
    hop = SR // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop).astype(np.float64)
    if not len(frames):
        return x
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    silent = db <= max(float(np.percentile(db, 95)) - 30.0, -55.0)
    padded = np.concatenate([[0], silent.astype(np.int8), [0]])
    starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
    keep, cursor = [], 0
    for a, b in zip(starts, ends):
        if a == 0 or b >= len(silent) or (b - a) / 100 <= max_pause_s:
            continue
        new = int(rng.uniform(0.5, 1.0) * max_pause_s * 100)
        head, tail = a + new // 2, b - (new - new // 2)
        keep.append(x[cursor: head * hop])
        cursor = tail * hop
    keep.append(x[cursor:])
    return np.concatenate(keep).astype(np.float32)


def unitize(x: np.ndarray, gap_s: float, cap_s: float) -> np.ndarray:
    """(n, 2) units in samples: the speech runs (runs over cap_s split by split_long), joined across gaps under gap_s
    and cut at a run boundary when a unit would pass cap_s."""
    runs = [piece for a, b in speech_runs(x) for piece in split_long(x, int(a), int(b), cap_s)]
    units = []
    for a, b in runs:
        if units and a - units[-1][1] < gap_s * SR and b - units[-1][0] <= cap_s * SR:
            units[-1][1] = b
        else:
            units.append([a, b])
    return np.array(units, np.int64).reshape(-1, 2)


class Side:
    """One speaker's audio and its units, taken in order from a random start. `used` counts the units taken since
    the last reset; a plan resets it to go through the units once more."""

    def __init__(self, audio: np.ndarray, units: np.ndarray, rng: np.random.Generator, name: str = ""):
        self.audio, self.units, self.name = audio, units, name
        self.cursor = int(rng.integers(len(units))) if len(units) else 0
        self.used = 0

    def left(self) -> int:
        return len(self.units) - self.used

    def take(self) -> tuple[float, int]:
        """(seconds, number) of the next unit."""
        if self.left() <= 0:
            raise RuntimeError(f"{self.name or 'side'} has no unit left")
        i = self.cursor % len(self.units)
        self.cursor += 1
        self.used += 1
        a, b = self.units[i]
        return (b - a) / SR, int(i)

    def piece(self, unit: int, offset_s: float, seconds: float) -> np.ndarray:
        """The unit's audio from offset_s for `seconds`, with a fade-out when it is cut before its end."""
        a, b = (int(v) for v in self.units[unit])
        start = a + int(round(offset_s * SR))
        stop = min(b, start + int(round(seconds * SR)))
        x = self.audio[start:stop].astype(np.float32)
        if stop < b:
            fade = min(len(x), int(round(FADE_S * SR)))
            if fade:
                x[len(x) - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return x


def render_track(plan: dict, side: Side, seconds: float = WINDOW_S) -> np.ndarray:
    """[seconds * 24 kHz] float32: every planned spurt filled by the unit it was planned from (plan["spurts"] and
    plan["units"], in step), digital zero elsewhere."""
    total = int(round(seconds * SR))
    out = np.zeros(total, np.float32)
    for (a, b), (unit, offset) in zip(plan["spurts"], plan["units"]):
        piece = side.piece(unit, offset, b - a)
        start = int(round(a * SR))
        piece = piece[:max(0, total - start)]
        out[start:start + len(piece)] = piece
    return out


# ---- finished targets ------------------------------------------------------------------------------------------

def target_speech_seconds(track, rate: int = SR) -> float:
    """Seconds of speech in a clean target (a torch tensor): its 10 ms frames above max(p95 - 30 dB, -55 dBFS). This
    is the measure the training uses to call a target active, so it is computed the same way (float32, torch)."""
    import torch

    hop = rate // 100
    frames = track[:track.numel() // hop * hop].float().reshape(-1, hop)
    if frames.numel() == 0:
        return 0.0
    level = 10 * torch.log10(frames.square().mean(1) + 1e-12)
    threshold = max(float(torch.quantile(level, 0.95)) - 30.0, -55.0)
    return float((level > threshold).sum()) / 100


def target_speech_runs(track, rate: int = SR, merge_s: float = MERGE_S, min_run_s: float = MIN_RUN_S,
                       pad_s: float = PAD_S) -> list[tuple[int, int]]:
    """[start, end) sample runs of speech in a clean target (a torch tensor): the frames of target_speech_seconds,
    gaps shorter than merge_s merged, runs shorter than min_run_s dropped, pad_s added on both sides."""
    import torch

    hop = rate // 100
    frames = track[:track.numel() // hop * hop].float().reshape(-1, hop)
    if frames.numel() == 0:
        return []
    level = 10 * torch.log10(frames.square().mean(1) + 1e-12)
    active = (level > max(float(torch.quantile(level, 0.95)) - 30.0, -55.0)).tolist()
    runs, start = [], None
    for k, on in enumerate(active + [False]):
        if on and start is None:
            start = k
        elif not on and start is not None:
            runs.append([start, k])
            start = None
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < round(merge_s * 100):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    pad, total = round(pad_s * 100), len(active)
    return [(max(0, a - pad) * hop, min(total, b + pad) * hop) for a, b in merged if b - a >= round(min_run_s * 100)]


# ---- mixture and tar members -----------------------------------------------------------------------------------

def piece_weights(rng: random.Random, k: int = 1) -> list[float]:
    """The mixture gain of each of k speakers: r ~ U(0.3, 0.7) times a gain of U(-5, 5) dB."""
    return [rng.uniform(0.3, 0.7) * 10 ** (rng.uniform(-5, 5) / 20) for _ in range(k)]


def capped(x: np.ndarray) -> np.ndarray:
    """x scaled down as a whole when its peak passes 0.99."""
    peak = float(np.abs(x).max())
    return x * (0.99 / peak) if peak > 0.99 else x


def add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    """A tar member with a zero time stamp, so equal samples give equal tars."""
    info = tarfile.TarInfo(name)
    info.size, info.mtime = len(data), 0
    tar.addfile(info, io.BytesIO(data))
