"""Single-speaker training samples from every indexed utterance of the eight corpora (CPU stages).

The corpora are LibriTTS-R (the index of scripts/dialoguesidon2/data/sim/index_libritts.py, its usable rows) and
VCTK, EARS, JVS, Expresso, BibleTTS, Hi-Fi-CAPTAIN and JSUT (the index of single/index_corpora.py). They form eight
sources; Hi-Fi-CAPTAIN's two languages are one source, and so are Expresso's read speech and conversations.

Work list. A chunk is about CHUNK_S seconds of consecutive utterances of one speaker, in the index's order (a
speaker's last chunk under MIN_CHUNK_S joins the one before it), or one channel of an Expresso conversation. A
source is rendered in PASSES passes over all its chunks. Each pass has its own pause types, pauses and
degradations, so a small corpus gives many differently degraded samples of the same speech. Per source and pass
the chunks are shuffled with a fixed seed and grouped into blocks of BLOCK chunks.

One chunk (render_chunk); every random draw comes from the seed and the chunk's key:

1. a pause type (single/pause_types.py). A read speaker's utterances have their inner pauses shortened as the type
   says, are joined with 1 s of silence and cut into units; a conversation channel gives its speech runs as units;
2. records of 120 s: the units one after another from a random unit on, each once, separated by pauses drawn from
   the type's table (at least 0.05 s). A record starts after at most LEAD_S of silence; a unit cut by a record's
   end continues at the start of the next. The chunk's last record is filled up with the chunk's units once more
   (not when the chunk has under MIN_CHUNK_S of units): noise and clipping are set from the whole record, so a
   mostly empty one would be degraded differently. The repeats are not counted as coverage;
3. a type that spreads the chunk over r records is kept with probability 1 / r, else another type is drawn. Types
   with long pauses need more records, and this keeps each type's share of the records at its draw probability;
4. each record is upsampled to 48 kHz, degraded (single/degrade.py), brought back to 24 kHz and peak-normalised;
   the mixture is the degraded track times one gain (r ~ U(0.3, 0.7) times U(-5, 5) dB), capped at a peak of 0.99;
5. the record is cut into four 30 s samples. A sample whose target has under 1 s of speech is dropped; the seconds
   of units placed in dropped samples are counted. A record whose units are exactly zero is not rendered.

Sample members: targets.flac (24 kHz, one channel: the clean target), mixture.flac (24 kHz mono: the degraded
track) and meta.json.

Stages; produce and verify resume, pack stops at an unfinished packing:

  produce  blocks of this task (every --tasks-th block): PARTS/<source>/<block>.tar and, written last, <block>.json
           with the coverage counts of its chunks
  verify   every index row is in exactly one chunk per pass, no audio is listed twice, every unit was placed in
           full, each corpus lost at most LIMITS of its utterances and of its placed speech, no speaker with at
           least EMPTY_SPEAKER_S placed per pass is without samples, and every source has at least MIN_SAMPLES
           samples; writes the report and exits 1 on any problem
  pack     runs verify's check, then writes each source's samples in a fixed random order to SLOTS x k tars of equal
           size (OUT/<source>/mf-<source>-NNNNN.tar, manifest.tsv, and last _packed.json)

Every stage stops when PARTS was made with other settings (seed, indexes, pause types, RENDER_VERSION).

  python single/produce_monologues.py produce --libritts-index L --corpora-index C --noise N --parts PARTS \
      --task 0 --tasks 4 --processes 32
  python single/produce_monologues.py verify --libritts-index L --corpora-index C --parts PARTS --report R.json
  python single/produce_monologues.py pack --libritts-index L --corpora-index C --parts PARTS --out OUT --processes 8
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import socket
import sys
import tarfile
import time
import zlib
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single import degrade, pause_types, units  # noqa: E402
from single.units import MEMBERS, PIECE, SR, WINDOW_S, sc  # noqa: E402

RENDER_VERSION = 1  # raise it whenever a change alters the samples
SEED = 20261201
ORDER_SEED = 0  # of the order of the chunks in blocks and of the samples in the packed tars
MIN_ACTIVE_S = 1.0  # a sample needs this much speech in its target
CHUNK_S = 240.0
MIN_CHUNK_S = 60.0
BLOCK = 16
LEAD_S = 2.0
TYPE_DRAWS = 500
RESULT_TIMEOUT_S = 3600  # a worker killed by the system never returns its chunk
PACK_TIMEOUT_S = 6 * 3600  # nor its source; for all the sources of a pack
SLOTS = 256  # readers of the training (32 processes x 8 workers); each needs its own tars of every source
TAR_SAMPLES = 200
MAX_TARS = 3 * SLOTS
EPS = 1e-6
# The index corpora and the source each belongs to.
SOURCES = {"libritts": "libritts", "vctk": "vctk", "ears": "ears", "jvs": "jvs", "jsut": "jsut", "bible": "bible",
           "hfc_en": "hfc", "hfc_ja": "hfc", "expresso": "expresso", "expresso_conv": "expresso"}
# The fewest samples a source must give. The training uses the same numbers as the sources' sampling weights.
MIN_SAMPLES = {"libritts": 151948, "vctk": 52998, "ears": 51991, "jvs": 47975, "expresso": 3412, "bible": 1924,
               "hfc": 1812, "jsut": 436}
# Passes per source: the fewest that reach MIN_SAMPLES, with a margin of two standard errors of a trial run's
# estimate of the samples per pass.
PASSES = {"libritts": 2, "vctk": 8, "ears": 4, "jvs": 14, "expresso": 1, "bible": 1, "hfc": 1, "jsut": 1}
# verify's limits per index corpus: the share of utterances that gave no unit, and the share of placed seconds
# that lie in dropped samples. 1 % allows for the few Expresso channels with under 2 s of audio.
LIMITS = {"utterances_without_unit": 0.01, "dropped_placed_seconds": 0.01}
# A speaker may be without samples only when less than this was placed per pass: some LibriTTS-R speakers have a
# single utterance of about 1 s, and a sample needs 1 s of measured speech.
EMPTY_SPEAKER_S = 2.0


# ---- the indexes and the work list -----------------------------------------------------------------------------

class Speakers:
    """LibriTTS-R's usable rows by speaker, the other corpora's read rows by (corpus, speaker) and Expresso's
    conversation rows; audio is read by offset from the indexes' memory-mapped PCM."""

    def __init__(self, libri: Path, corpora: Path):
        self.libri_root, self.corpora_root = Path(libri), Path(corpora)
        self.libri, self.corpora = defaultdict(list), defaultdict(list)
        with open(self.libri_root / "index.tsv") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["usable"] == "1":
                    self.libri[row["speaker"]].append(row)
        for rows in self.libri.values():
            rows.sort(key=lambda r: (int(r["chapter"]), int(r["para"]), int(r["sent"])))
        self.conversations = []
        with open(self.corpora_root / "index.tsv") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["kind"] == "conversation":
                    self.conversations.append(row)
                else:
                    self.corpora[(row["corpus"], row["speaker"])].append(row)
        self._pcm: dict = {}

    def pcm(self, path: Path):
        if path not in self._pcm:
            self._pcm[path] = np.load(path, mmap_mode="r")
        return self._pcm[path]


def chunk_ranges(seconds: list[float], target: float = CHUNK_S, minimum: float = MIN_CHUNK_S
                 ) -> list[tuple[int, int]]:
    """Consecutive [start, stop) ranges over one speaker's utterances, each reaching `target` seconds; a last range
    under `minimum` seconds joins the one before it. Every utterance is in exactly one range."""
    ranges, start, total = [], 0, 0.0
    for k, length in enumerate(seconds):
        total += length
        if total >= target:
            ranges.append((start, k + 1))
            start, total = k + 1, 0.0
    if start < len(seconds):
        if ranges and total < minimum:
            ranges[-1] = (ranges[-1][0], len(seconds))
        else:
            ranges.append((start, len(seconds)))
    return ranges


def work_list(speakers: Speakers) -> list[dict]:
    """Every chunk of every speaker and every channel of every conversation, in a fixed order."""
    chunks = []

    def of_speaker(corpus: str, speaker: str, rows: list[dict]) -> None:
        for start, stop in chunk_ranges([int(r["length"]) / SR for r in rows]):
            chunks.append({"corpus": corpus, "speaker": speaker, "start": start, "stop": stop})

    for speaker in sorted(speakers.libri):
        of_speaker("libritts", speaker, speakers.libri[speaker])
    for corpus, speaker in sorted(speakers.corpora):
        of_speaker(corpus, speaker, speakers.corpora[(corpus, speaker)])
    for k in range(len(speakers.conversations)):
        for channel in (0, 1):
            chunks.append({"corpus": "expresso_conv", "speaker": f"conversation{k}", "conversation": k,
                           "channel": channel})
    return chunks


def blocks(chunks: list[dict], passes: dict[str, int] | None = None, size: int | None = None
           ) -> list[tuple[str, str, list[dict]]]:
    """(source, block name, chunks with their pass): for each pass of a source, its chunks in a fixed random order,
    `size` per block. A block depends on its source and pass only."""
    passes = PASSES if passes is None else passes
    size = BLOCK if size is None else size
    by_source: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_source.setdefault(SOURCES[chunk["corpus"]], []).append(chunk)
    out = []
    for source, items in sorted(by_source.items()):
        for k_pass in range(passes[source]):
            order = [{**chunk, "pass": k_pass} for chunk in items]
            random.Random(f"{ORDER_SEED}:{source}:{k_pass}").shuffle(order)
            out += [(source, f"{source}-p{k_pass:02d}-{k // size:05d}", order[k: k + size])
                    for k in range(0, len(order), size)]
    return out


def task_blocks(every: list, task: int, tasks: int) -> list:
    """The blocks of one task: every `tasks`-th."""
    return every[task::tasks]


def chunk_key(chunk: dict) -> str:
    """The chunk and its pass; every random draw of the chunk comes from it."""
    tail = f"ch{chunk['channel']}" if "conversation" in chunk else f"{chunk['start']}-{chunk['stop']}"
    return f"full/p{chunk['pass']:02d}/{chunk['corpus']}/{chunk['speaker']}/{tail}"


# ---- units and records -----------------------------------------------------------------------------------------

def material(speakers: Speakers, chunk: dict) -> tuple[str, list[np.ndarray] | dict, list[str]]:
    """(speaker label, utterances or a conversation channel, the utterances' ids). LibriTTS-R's utterances are set
    to the active level here; the other corpora's index stores them levelled."""
    corpus, speaker = chunk["corpus"], chunk["speaker"]
    if corpus == "expresso_conv":
        row = speakers.conversations[chunk["conversation"]]
        n, channel = int(row["length"]), chunk["channel"]
        data = speakers.pcm(speakers.corpora_root / row["file"])
        x = np.asarray(data[int(row["offset"]): int(row["offset"]) + 2 * n], np.float32).reshape(n, 2).T / 32768
        name = f"expresso_conv:{row['utt'].split('/')[-1]}:ch{channel}"
        return name, {"audio": x[channel].copy(), "units": units.speech_runs(x[channel])}, [f"{row['utt']}:ch{channel}"]
    rows = (speakers.libri[speaker] if corpus == "libritts" else speakers.corpora[(corpus, speaker)])
    out, ids = [], []
    for row in rows[chunk["start"]: chunk["stop"]]:
        if corpus == "libritts":
            data = speakers.pcm(speakers.libri_root / "pcm" / row["subset"] / f"data-{int(row['tar']):05d}.npy")
            offset = int(row["pcm_offset"])
            x = units.active_level(np.asarray(data[offset: offset + int(row["length"])], np.float32) / 32768)
        else:
            data = speakers.pcm(speakers.corpora_root / row["file"])
            x = np.asarray(data[int(row["offset"]): int(row["offset"]) + int(row["length"])], np.float32) / 32768
        out.append(x)
        ids.append(str(row.get("utt", "")))
    return f"{corpus}:{speaker}", out, ids


def full_side(data, rng: np.random.Generator, name: str, unit_gap: float, inner_pause: float | None,
              max_unit: float) -> tuple[units.Side, int]:
    """(the speaker's audio and units, utterances without a unit)."""
    if isinstance(data, dict):
        audio, found, missing = data["audio"], data["units"], int(len(data["units"]) == 0)
    else:
        pieces, spans, position = [], [], 0
        for x in data:
            if inner_pause:
                x = units.compress_pauses(x, inner_pause, rng)
            pieces += [x, np.zeros(SR, np.float32)]
            spans.append((position, position + len(x)))
            position += len(x) + SR
        audio = np.concatenate(pieces)
        found = units.unitize(audio, unit_gap, max_unit)
        missing = sum(not any(a < stop and b > start for a, b in found) for start, stop in spans)
    found = np.asarray(found, np.int64).reshape(-1, 2)
    return units.Side(audio, found, rng, name=name), missing


def full_plan(side: units.Side, pause_table: dict, rng: np.random.Generator, carry: tuple | None, fill: bool = False,
              seconds: float = WINDOW_S) -> tuple[dict, tuple | None, int, bool]:
    """(one record's plan, carry, number of its spurts that count, whether the side is finished): the side's next
    units one after another with the type's pauses, starting after at most LEAD_S of silence, with the unit the last
    record cut (carry: unit, seconds already placed, length) first. A unit cut by the record's end is returned as
    the next carry. When the units run out, the plan ends; with fill, it goes on with the side's units again up to
    the record's end. These repeats come after the spurts that count, and a repeat cut by the end is not carried."""
    spurts, placed = [], []
    counted = None  # the spurts before the first repeat
    t = 0.0 if carry is not None else float(rng.uniform(0, LEAD_S))
    while t < seconds - EPS:
        if carry is not None:
            (unit, offset, length), carry = carry, None
        else:
            if side.left() == 0:
                if not fill or not len(side.units):
                    break
                side.used = 0
                counted = len(spurts) if counted is None else counted
            length, unit = side.take()
            offset = 0.0
        end = t + length - offset
        spurts.append((t, min(end, seconds)))
        placed.append((unit, offset))
        if end > seconds + EPS:
            carry = (unit, offset + seconds - t, length) if counted is None else None
            break
        t = end + max(0.05, sc.draw(pause_table, rng))
    finished = counted is not None or (carry is None and side.left() == 0)
    plan = {"spurts": spurts, "units": placed, "events": {"hold": len(spurts)}}
    return plan, carry, len(spurts) if counted is None else counted, finished


def plan_records(side: units.Side, pause_table: dict, rng: np.random.Generator) -> list[tuple[dict, int]]:
    """[(plan, number of its spurts that count)] of a side's records, every unit once; none without units."""
    if not len(side.units):
        return []
    total = float(sum((b - a) / SR for a, b in side.units))
    records, carry, finished = [], None, False
    while not finished:
        plan, carry, counted, finished = full_plan(side, pause_table, rng, carry, fill=total >= MIN_CHUNK_S)
        records.append((plan, counted))
    return records


def draw_type(data, name: str, rng: np.random.Generator, table: dict) -> tuple:
    """(type, side, utterances without a unit, records, draws): a type kept with probability 1 / its records. The
    expected records of a type are then its draw probability, as if each record drew its own type."""
    for attempt in range(1, TYPE_DRAWS + 1):
        conv = pause_types.draw_type(rng, table)
        side, missing = full_side(data, rng, name, conv["unit_gap_s"], conv["inner_pause_s"], conv["max_unit_s"])
        records = plan_records(side, conv["pause_s"], rng)
        if not records or rng.random() * len(records) < 1.0:
            return conv, side, missing, records, attempt
    raise RuntimeError(f"{name}: no pause type in {TYPE_DRAWS} draws")


def render_record(record: str, seed: int, min_active_s: float, conv: dict, label: str, plan: dict, track: np.ndarray,
                  type_attempts: int, shards: list[Path]) -> list[tuple]:
    """[(piece, targets flac, mixture flac, meta)] of the kept 30 s samples of one rendered 120 s track."""
    import torch

    speaker_seed = random.Random(f"{seed}:speaker0").randrange(2 ** 31)
    weights = units.piece_weights(random.Random(f"{seed}:record"), 1)
    clean, noisy, applied = degrade.degrade_24k(track, speaker_seed, shards)
    mixture = units.capped((weights[0] * noisy).astype(np.float32))  # capped over the record, not per sample
    rows = []
    for piece in range(WINDOW_S * SR // PIECE):
        a0, a1 = piece * PIECE, (piece + 1) * PIECE
        target = clean[a0:a1].astype(np.float32)
        seconds = round(units.target_speech_seconds(torch.from_numpy(target)), 2)
        if seconds < min_active_s:
            continue
        runs = [[round(a / SR, 3), round(b / SR, 3)] for a, b in units.target_speech_runs(torch.from_numpy(target))]
        t0, t1 = a0 / SR, a1 / SR
        planned = [[round(max(a, t0) - t0, 3), round(min(b, t1) - t0, 3)] for a, b in plan["spurts"]
                   if b > t0 and a < t1]
        meta = {"n": 1, "active": [True], "seconds": [seconds], "runs": [runs], "timing": "full-coverage",
                "degradation": "per-speaker", "chain": [applied], "seeds": [speaker_seed],
                "weights": [round(w, 4) for w in weights], "weights_scope": "record", "record": record,
                "piece": piece, "speakers": [label], "planned": [planned], "type": dict(conv["params"]),
                "events": plan["events"], "type_attempts": type_attempts, "clip": "speech-quantiles"}
        rows.append((piece, degrade.flac(target[:, None]), degrade.flac(mixture[a0:a1]), meta))
    return rows


_STATE: dict = {}


def render_chunk(job: tuple) -> tuple[list[tuple], dict]:
    """([(targets flac, mixture flac, meta)], coverage counts) of one chunk."""
    chunk, seed, min_active_s = job
    key = chunk_key(chunk)
    rng = np.random.default_rng(zlib.crc32(f"{seed}:{key}".encode()))
    name, data, ids = material(_STATE["speakers"], chunk)
    conv, side, missing, records, draws = draw_type(data, name, rng, _STATE["types"])
    total = float(sum((b - a) / SR for a, b in side.units))
    stats = {"key": key, "corpus": chunk["corpus"], "speaker": chunk["speaker"], "pass": chunk["pass"],
             "utterances": len(ids), "utterances_without_unit": missing, "units": len(side.units),
             "unit_seconds": total, "placed_seconds": 0.0, "repeated_seconds": 0.0, "records": len(records),
             "samples": 0, "dropped_placed_seconds": 0.0, "type_draws": draws}
    samples = []
    for k, (plan, counted) in enumerate(records):
        record = f"{key}/{k}"
        record_seed = zlib.crc32(f"{seed}:{record}".encode())
        rows = []
        track = units.render_track(plan, side)
        if track.any():  # normalising an all-zero record would give NaN
            rows = render_record(record, record_seed, min_active_s, conv, name, plan, track, draws, _STATE["noise"])
        kept = {row[0] for row in rows}
        for i, (a, b) in enumerate(plan["spurts"]):
            if i >= counted:
                stats["repeated_seconds"] += b - a
                continue
            stats["placed_seconds"] += b - a
            for piece in range(int(WINDOW_S * SR // PIECE)):
                if piece not in kept:
                    low, high = piece * PIECE / SR, (piece + 1) * PIECE / SR
                    stats["dropped_placed_seconds"] += max(0.0, min(b, high) - max(a, low))
        for _, targets, mixture, meta in rows:
            meta.update(chunk=key, counted_spurts=counted)
            samples.append((targets, mixture, meta))
        stats["samples"] += len(rows)
    return samples, stats


# ---- stages ----------------------------------------------------------------------------------------------------

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def settings(args) -> dict:
    """What decides the samples of a chunk: the same for every stage over one parts folder. A missing file is an
    error."""
    return {"render_version": RENDER_VERSION, "seed": SEED, "min_active_s": MIN_ACTIVE_S,
            "pause_types": digest(pause_types.TABLE), "libritts_index": digest(args.libritts_index / "index.tsv"),
            "corpora_index": digest(args.corpora_index / "index.tsv")}


def check_settings(parts: Path, wanted: dict, create: bool = False) -> None:
    """Stop unless the parts were made with these settings. produce records them in an empty folder; the tasks of a
    production start together, so the first link wins and the others compare."""
    path = parts / "_settings.json"
    if create and not path.exists():
        if any(parts.glob("*/*.json")):
            raise SystemExit(f"{parts} has blocks but no {path.name}")
        parts.mkdir(parents=True, exist_ok=True)
        own = parts / f"_settings.{socket.gethostname()}.{os.getpid()}"
        own.write_text(json.dumps(wanted, indent=1) + "\n")
        try:
            os.link(own, path)
        except FileExistsError:
            pass
        own.unlink()
    if not path.exists():
        raise SystemExit(f"{path} is missing")
    stored = json.loads(path.read_text())
    if stored != wanted:
        changed = {k: (stored.get(k), wanted.get(k)) for k in set(stored) | set(wanted)
                   if stored.get(k) != wanted.get(k)}
        raise SystemExit(f"{parts} was made with other settings: {changed}")


def raise_file_limit(target: int = 4096) -> None:
    """Every worker keeps a memory map per PCM file it has read, and pack a writer per tar. Never lowers the
    limit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    print(f"open files: {soft} before, {resource.getrlimit(resource.RLIMIT_NOFILE)[0]} now", flush=True)


def all_blocks(args) -> list[tuple[str, str, list[dict]]]:
    return blocks(work_list(Speakers(args.libritts_index, args.corpora_index)))


def produce(args) -> None:
    check_settings(args.parts, settings(args), create=True)
    raise_file_limit()
    speakers = Speakers(args.libritts_index, args.corpora_index)
    _STATE.update(speakers=speakers, types=pause_types.load(), noise=degrade.noise_shards(args.noise))
    mine = task_blocks(blocks(work_list(speakers)), args.task, args.tasks)
    tag = f"{socket.gethostname()}.{os.getpid()}"
    todo = [b for b in mine if not (args.parts / b[0] / f"{b[1]}.json").exists()]
    jobs = [(chunk, SEED, MIN_ACTIVE_S) for _, _, chunks in todo for chunk in chunks]
    started, samples_written = time.time(), 0
    print(f"task {args.task} of {args.tasks}: {len(mine)} blocks, {len(todo)} to do, {len(jobs)} chunks", flush=True)
    with get_context("fork").Pool(args.processes) as pool:
        results = pool.imap(render_chunk, jobs, chunksize=1)
        for k, (source, name, chunks) in enumerate(todo):
            folder = args.parts / source
            folder.mkdir(parents=True, exist_ok=True)
            # Two runs may render one block (a restarted task); each writes its own files, with the same samples.
            partial, stats, count = folder / f"{name}.tar.partial-{tag}", [], 0
            with tarfile.open(partial, "w") as tar:
                for _ in chunks:
                    samples, chunk_stats = results.next(timeout=RESULT_TIMEOUT_S)
                    stats.append(chunk_stats)
                    for targets, mixture, meta in samples:
                        key = f"mf-{name}-{count:05d}"
                        units.add_member(tar, f"{key}.targets.flac", targets)
                        units.add_member(tar, f"{key}.mixture.flac", mixture)
                        units.add_member(tar, f"{key}.meta.json", json.dumps(meta).encode())
                        count += 1
            partial.rename(folder / f"{name}.tar")
            # The .json is the block's "done" mark and is written last.
            mark = folder / f"{name}.json.partial-{tag}"
            mark.write_text(json.dumps({"samples": count, "chunks": stats}) + "\n")
            mark.rename(folder / f"{name}.json")
            samples_written += count
            print(f"task {args.task}: block {k + 1}/{len(todo)} {name}: {count} samples, {samples_written} in all, "
                  f"{time.time() - started:.0f} s", flush=True)
    print(f"task {args.task} done", flush=True)


def index_rows(libri: Path, corpora: Path) -> tuple[Counter, int]:
    """(utterances of each source in the index files, LibriTTS-R rows not marked usable): an Expresso conversation
    counts once per channel. Stops when an index lists the same audio twice."""
    counts, unusable, seen = Counter(), 0, set()
    with open(libri / "index.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["usable"] == "1":
                counts["libritts"] += 1
                place = ("libritts", row["subset"], row["tar"], row["pcm_offset"])
                if place in seen:
                    raise SystemExit(f"{place} is listed twice")
                seen.add(place)
            else:
                unusable += 1
    with open(corpora / "index.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            counts[SOURCES[row["corpus"]]] += 2 if row["kind"] == "conversation" else 1
            place = (row["file"], row["offset"])
            if place in seen:
                raise SystemExit(f"{place} is listed twice")
            seen.add(place)
    return counts, unusable


def coverage(expected: list[tuple[str, str, list[dict]]], parts: Path) -> dict:
    """The stored coverage counts of every expected block against the work list, in total per source and per index
    corpus. "problems" lists what is missing: blocks not done, chunks stored twice or not at all, units not placed
    in full, corpora over LIMITS, and speakers without samples from EMPTY_SPEAKER_S or more placed per pass. Every
    speaker without samples is listed with the seconds placed per pass."""
    wanted = Counter(chunk_key(c) for _, _, chunks in expected for c in chunks)
    seen: Counter = Counter()
    samples: Counter = Counter()  # per speaker, as placed and passes
    placed: Counter = Counter()
    passes: dict[str, set] = {}
    problems, per_source, per_corpus = [], {}, {}
    for source in sorted({source for source, _, _ in expected}):
        names = {name for block_source, name, _ in expected if block_source == source}
        for extra in sorted({p.stem for p in (parts / source).glob("*.json")} - names):
            problems.append(f"{source}/{extra} is not an expected block")
    for source, name, _ in expected:
        path = parts / source / f"{name}.json"
        if not path.exists():
            problems.append(f"{source}/{name} is not done")
            continue
        block = json.loads(path.read_text())
        entry = per_source.setdefault(source, Counter())
        entry["samples"] += block["samples"]
        for s in block["chunks"]:
            seen[s["key"]] += 1
            who = f"{s['corpus']}/{s['speaker']}"
            samples[who] += s["samples"]
            placed[who] += s["placed_seconds"]
            passes.setdefault(who, set()).add(s["pass"])
            of_corpus = per_corpus.setdefault(s["corpus"], Counter())
            of_corpus["samples"] += s["samples"]
            for field in ("utterances", "utterances_without_unit", "units", "unit_seconds", "placed_seconds",
                          "repeated_seconds", "records", "dropped_placed_seconds", "type_draws"):
                entry[field] += s[field]
                of_corpus[field] += s[field]
            if abs(s["unit_seconds"] - s["placed_seconds"]) > 0.01 * max(1, s["records"]):
                problems.append(f"{s['key']}: {s['placed_seconds']:.3f} s placed of {s['unit_seconds']:.3f} s")
    for key in (wanted - seen) + (seen - wanted):
        problems.append(f"{key}: expected {wanted[key]} time(s), stored {seen[key]}")
    empty = {who: placed[who] / len(passes[who]) for who in sorted(samples) if samples[who] == 0}
    for who, seconds in empty.items():
        if seconds >= EMPTY_SPEAKER_S:
            problems.append(f"{who}: no sample from {seconds:.2f} s placed per pass")
    for corpus, entry in sorted(per_corpus.items()):
        for field, base in (("utterances_without_unit", "utterances"), ("dropped_placed_seconds", "placed_seconds")):
            if entry[field] > LIMITS[field] * entry[base]:
                problems.append(f"corpus {corpus}: {field} is {entry[field]:.1f} of {entry[base]:.1f}, "
                                f"over {LIMITS[field]}")

    def rounded(totals: dict[str, Counter]) -> dict:
        return {name: {f: (round(v, 2) if isinstance(v, float) else v) for f, v in entry.items()}
                for name, entry in sorted(totals.items())}

    return {"sources": rounded(per_source), "corpora": rounded(per_corpus), "chunks": sum(wanted.values()),
            "speakers_without_samples": {who: round(seconds, 2) for who, seconds in empty.items()},
            "problems": problems}


def check(expected: list[tuple[str, str, list[dict]]], parts: Path, rows: Counter, unusable: int,
          passes: dict[str, int], minimum: dict[str, int]) -> dict:
    """The coverage report with the utterances stored against the index rows of every pass and the samples against
    the fewest wanted; "problems" lists every mismatch."""
    report = coverage(expected, parts)
    for source in sorted(set(rows) | set(minimum)):
        entry = report["sources"].setdefault(source, {})
        want = rows[source] * passes[source]
        entry.update(passes=passes[source], index_utterances=rows[source], min_samples=minimum[source])
        if entry.get("utterances", 0) != want:
            report["problems"].append(f"{source}: {entry.get('utterances', 0)} utterances stored, {want} expected "
                                      f"({rows[source]} in the index x {passes[source]} passes)")
        if entry.get("samples", 0) < minimum[source]:
            report["problems"].append(f"{source}: {entry.get('samples', 0)} samples, fewer than the "
                                      f"{minimum[source]} wanted")
    report["libritts_rows_not_usable"] = unusable
    return report


def verify(args) -> None:
    check_settings(args.parts, settings(args))
    rows, unusable = index_rows(args.libritts_index, args.corpora_index)
    report = check(all_blocks(args), args.parts, rows, unusable, PASSES, MIN_SAMPLES)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({**report, "problems": report["problems"][:20]}, indent=1), flush=True)
    if report["problems"]:
        raise SystemExit(f"{len(report['problems'])} problems")


def tar_count(samples: int) -> int:
    """SLOTS x k tars of about TAR_SAMPLES samples each, at most MAX_TARS."""
    if samples < SLOTS:
        raise ValueError(f"{samples} samples cannot fill {SLOTS} tars")  # a pool passes on no SystemExit
    return min(MAX_TARS, SLOTS * max(1, round(samples / (SLOTS * TAR_SAMPLES))))


def read_samples(path: Path):
    """(key, {extension: bytes}) of every sample of a tar, in order."""
    with tarfile.open(path, mode="r|") as tar:
        key, parts = None, {}
        for member in tar:
            name, _, extension = member.name.partition(".")
            if key is not None and name != key:
                yield key, parts
                parts = {}
            key = name
            parts[extension] = tar.extractfile(member).read()
        if key is not None:
            yield key, parts


def deal(marks: list[Path], paths: list[Path], order: list[int]) -> list[int]:
    """Write the blocks' samples to the tars, sample i to tar order[i] % tars, and return the tars' sizes."""
    writers = [tarfile.open(path, "w") for path in paths]
    sizes, index = [0] * len(paths), 0
    for mark in marks:
        for key, sample in read_samples(mark.with_suffix(".tar")):
            if set(sample) != set(MEMBERS):
                raise RuntimeError(f"{mark.stem}: {key} has {sorted(sample)}")
            k = order[index] % len(paths)
            for extension in MEMBERS:
                units.add_member(writers[k], f"{key}.{extension}", sample[extension])
            sizes[k] += 1
            index += 1
    for writer in writers:
        writer.close()
    return sizes


def reorder(dealt: Path, path: Path, seed: str) -> list[tuple[str, str, float]]:
    """Write a dealt tar's samples to another file in a random order fixed by the seed, each with its members
    together; return (key, speaker, seconds) in this order. The samples are in memory only during the call."""
    samples = list(read_samples(dealt))
    random.Random(seed).shuffle(samples)
    rows = []
    with tarfile.open(path, "w") as tar:
        for key, sample in samples:
            for extension in MEMBERS:
                units.add_member(tar, f"{key}.{extension}", sample[extension])
            meta = json.loads(sample["meta.json"])
            rows.append((key, meta["speakers"][0], meta["seconds"][0]))
    return rows


def pack_source(parts: Path, out: Path, source: str, names: list[str]) -> dict:
    """The samples of exactly the named blocks of one source in equal tars, in a fixed random order (which tar, and
    the place in it). No tar has its name before all are complete; the summary is written last. Making the source's
    folder is the lock against a second packing. Errors are raised as RuntimeError, which the pool passes on."""
    target = out / source
    summary_path = target / "_packed.json"
    marks = [parts / source / f"{name}.json" for name in sorted(names)]
    if {p.name for p in marks} != {p.name for p in (parts / source).glob("*.json")}:
        raise RuntimeError(f"{source}: the blocks in {parts / source} are not the expected ones")
    counts = [json.loads(p.read_text())["samples"] for p in marks]
    made_with = json.loads((parts / "_settings.json").read_text())
    layout = [SLOTS, TAR_SAMPLES, MAX_TARS]
    content = hashlib.sha256(json.dumps([made_with, layout, [[p.stem, n] for p, n in zip(marks, counts)]],
                                        sort_keys=True).encode()).hexdigest()
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["content"] != content:
            raise RuntimeError(f"{target} was packed from other blocks, settings or with another tar layout")
        wanted = [f"mf-{source}-{k:05d}.tar" for k in range(summary["tars"])]
        if sorted(p.name for p in target.glob("*.tar")) != wanted or any(target.glob("*.partial*")):
            raise RuntimeError(f"{target} has not exactly the {summary['tars']} tars of its packing, or unfinished "
                               f"files; clear it and pack again")
        return summary
    count = sum(counts)
    tars = tar_count(count)
    order = list(range(count))
    random.Random(f"{ORDER_SEED}:pack:{source}").shuffle(order)
    out.mkdir(parents=True, exist_ok=True)  # another source may be packed at the same time
    try:
        target.mkdir()
    except FileExistsError:
        raise RuntimeError(f"{target} exists without {summary_path.name}: another pack may be running, or a packing "
                           f"was not finished; clear it when no pack is running") from None
    paths = [target / f"mf-{source}-{k:05d}.tar" for k in range(tars)]
    dealt, partial = ([Path(f"{path}{end}.partial") for path in paths] for end in (".dealt", ""))
    sizes = deal(marks, dealt, order)
    if sum(sizes) != count or max(sizes) - min(sizes) > 1:
        raise RuntimeError(f"{source}: packed {sum(sizes)} of {count} samples, {min(sizes)}-{max(sizes)} per tar")
    seconds = 0.0
    manifest = target / "manifest.tsv.partial"
    with open(manifest, "w") as f:
        f.write("sample\ttar\tspeaker\tseconds\n")
        for k, path in enumerate(paths):
            rows = reorder(dealt[k], partial[k], f"{ORDER_SEED}:pack:{source}:{k}")
            if len(rows) != sizes[k]:
                raise RuntimeError(f"{path.name}: {len(rows)} of its {sizes[k]} samples were read back")
            dealt[k].unlink()
            f.writelines(f"{key}\t{path.name}\t{speaker}\t{length}\n" for key, speaker, length in rows)
            seconds += sum(length for _, _, length in rows)
    for k, path in enumerate(paths):
        os.replace(partial[k], path)
    os.replace(manifest, target / "manifest.tsv")
    summary = {"source": source, "samples": count, "tars": tars, "samples_per_tar": [min(sizes), max(sizes)],
               "speech_hours": round(seconds / 3600, 2), "blocks": len(marks), "content": content,
               "settings": made_with}
    unfinished = target / f"{summary_path.name}.partial"
    unfinished.write_text(json.dumps(summary) + "\n")
    os.replace(unfinished, summary_path)
    return summary


def pack(args) -> None:
    check_settings(args.parts, settings(args))
    raise_file_limit()
    expected = all_blocks(args)
    report = check(expected, args.parts, *index_rows(args.libritts_index, args.corpora_index), PASSES, MIN_SAMPLES)
    if report["problems"]:
        raise SystemExit("not packed: " + "; ".join(report["problems"][:5]))
    names: dict[str, list[str]] = {}
    for source, name, _ in expected:
        names.setdefault(source, []).append(name)
    jobs = [(args.parts, args.out, source, names[source]) for source in sorted(names)]
    with get_context("fork").Pool(min(len(jobs), args.processes)) as pool:
        for summary in pool.starmap_async(pack_source, jobs, chunksize=1).get(timeout=PACK_TIMEOUT_S):
            print(json.dumps(summary), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("produce", "verify", "pack"))
    parser.add_argument("--libritts-index", type=Path, required=True, help="index of sim/index_libritts.py")
    parser.add_argument("--corpora-index", type=Path, required=True, help="index of single/index_corpora.py")
    parser.add_argument("--parts", type=Path, required=True, help="the blocks' folder")
    parser.add_argument("--noise", type=Path, help="produce: directory with the noise shards (*.tar.gz)")
    parser.add_argument("--out", type=Path, help="pack: the packed sources' root")
    parser.add_argument("--report", type=Path, help="verify: the coverage report")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--processes", type=int, default=32)
    args = parser.parse_args(argv)
    if not 0 <= args.task < args.tasks:
        raise SystemExit("--task must be from 0 to --tasks - 1")
    if args.stage == "produce":
        if args.noise is None:
            raise SystemExit("produce needs --noise")
        produce(args)
    elif args.stage == "verify":
        if args.report is None:
            raise SystemExit("verify needs --report")
        verify(args)
    else:
        if args.out is None:
            raise SystemExit("pack needs --out")
        pack(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
