"""Single-speaker training samples from FLEURS-R's training split, one utterance per sample (CPU stage).

FLEURS-R has no speaker ids, so a sample holds one utterance: one speaker for certain. Input: --fleurs DIR with
data-*.tar.gz whose members are <language>/.../<id>.wav (a name may carry a further suffix, as in <id>.wav.audio.wav).
The first folder of a member's name is its language.

Per utterance, with every random draw from the seed and the member's name:

1. mono, resampled to 24 kHz, set to an active level of -26 dBFS (peak at most 0.99) and cut to 30 s;
2. placed at a random offset in 30 s of silence;
3. upsampled to 48 kHz, degraded (single/degrade.py), brought back to 24 kHz and peak-normalised;
4. the mixture is the degraded track times one gain (r ~ U(0.3, 0.7) times U(-5, 5) dB), capped at a peak of 0.99;
5. dropped when its target has under 1 s of speech.

Sample members: targets.flac (24 kHz, one channel), mixture.flac (24 kHz mono) and meta.json.

Output: one tar per input shard (OUT/<shard>.tar), a manifest OUT/<shard>.tsv and the counts OUT/<shard>.json. Each
process writes its own partial files and renames them, the .json last. A rerun skips a shard whose three files are
there with the same settings and renders a shard again when it has no .json or lacks its tar or manifest. At a
.json with other settings it stops: use a new folder.

  python single/produce_utterances.py --fleurs FLEURS_R/train --noise NOISE --out OUT --task 0 --tasks 2 --processes 32
  python single/produce_utterances.py --fleurs FLEURS_R/train --out OUT --check

--check exits 1 unless every input shard has its tar, manifest and counts for these settings, no other tar is
there, every utterance was written or dropped for too little speech, and the headers of every tar (no audio is
decoded) give the counted number of samples, each with exactly its three members.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import socket
import sys
import tarfile
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single import degrade, units  # noqa: E402
from single.units import MEMBERS, PIECE, SR  # noqa: E402

MANIFEST_COLUMNS = ["mixture", "record", "lang", "seconds"]
RENDER_VERSION = 1  # raise it whenever a change alters the samples
SEED = 20261124
MIN_ACTIVE_S = 1.0
# Seconds to wait for the next finished shard: a worker killed by the system never returns its shard. A shard of
# about 500 utterances takes about half an hour.
SHARD_TIMEOUT_S = 3 * 3600


def task_shards(shards: list, task: int, tasks: int) -> list:
    """The shards of one task: every `tasks`-th, so the tasks together take each shard once."""
    return shards[task::tasks]


def made_with(seed: int = SEED, min_active_s: float = MIN_ACTIVE_S) -> dict:
    """What decides a shard's samples; stored with its counts and compared by a rerun and by --check."""
    return {"render_version": RENDER_VERSION, "seed": seed, "min_active_s": min_active_s}


def finished(out: Path, name: str, made: dict) -> bool:
    """Whether a shard's three files are there, made as `made`. Stops at a .json made otherwise."""
    mark = out / f"{name}.json"
    if not mark.exists():
        return False  # not started or interrupted
    counts = json.loads(mark.read_text())
    found = {key: counts.get(key) for key in made}
    if found != made:  # a SystemExit would not leave a pool worker
        raise RuntimeError(f"{mark} was made with {found}, not {made}: use a new folder")
    return all((out / f"{name}{suffix}").exists() for suffix in (".tar", ".tsv"))


def render_piece(x24: np.ndarray, name: str, lang: str, seed: int, min_active_s: float, shards: list[Path]):
    """(targets flac, mixture flac, meta) of one utterance, or None when it has too little speech."""
    import torch

    rng = random.Random(f"{seed}:place")
    y = units.level_capped(x24.astype(np.float32))
    y = y[:PIECE]
    offset = rng.randrange(PIECE - len(y) + 1)
    piece = np.zeros(PIECE, np.float32)
    piece[offset: offset + len(y)] = y
    clean, noisy, applied = degrade.degrade_24k(piece, seed, shards)
    seconds = round(units.target_speech_seconds(torch.from_numpy(clean)), 2)
    if seconds < min_active_s:
        return None
    weights = units.piece_weights(random.Random(f"{seed}:record"), 1)
    mixture = units.capped((weights[0] * noisy).astype(np.float32))
    runs = [[round(a / SR, 3), round(b / SR, 3)] for a, b in units.target_speech_runs(torch.from_numpy(clean))]
    meta = {"n": 1, "active": [True], "seconds": [seconds], "runs": [runs], "timing": "single-utterance",
            "degradation": "per-speaker", "chain": [applied], "seeds": [seed],
            "weights": [round(w, 4) for w in weights], "weights_scope": "piece", "record": name, "piece": 0,
            "speakers": [f"fleursr:{lang}:{Path(name).name.split('.')[0]}"],
            "planned": [[[round(offset / SR, 3), round((offset + len(y)) / SR, 3)]]], "lang": lang,
            "clip": "speech-quantiles"}
    return degrade.flac(clean[:, None]), degrade.flac(mixture), meta


def one_shard(job: tuple) -> tuple[str, int, int]:
    import soundfile
    import torch
    import torchaudio

    shard, out, base_seed, min_active_s, shards = job
    name = shard.name.split(".")[0]
    made = made_with(base_seed, min_active_s)
    if finished(out, name, made):
        return name, -1, 0
    samples, rows, seen = [], [], 0
    counts = {**made, "seen": 0, "written": 0, "too_little_speech": 0, "cut_at_30_s": 0, "audio_seconds": 0.0,
              "speech_seconds": 0.0}
    with tarfile.open(shard, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            seen += 1
            lang = member.name.split("/")[0]
            x, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            x = x.mean(1)
            if rate != SR:
                x = torchaudio.functional.resample(torch.from_numpy(x).view(1, -1), rate, SR).reshape(-1).numpy()
            counts["cut_at_30_s"] += len(x) > PIECE
            counts["audio_seconds"] += len(x) / SR
            seed = zlib.crc32(f"{base_seed}:{member.name}".encode())
            result = render_piece(x, member.name, lang, seed, min_active_s, shards)
            if result is None:
                counts["too_little_speech"] += 1
                continue
            counts["speech_seconds"] += result[2]["seconds"][0]
            samples.append(result)
            rows.append({"record": member.name, "lang": lang, "seconds": result[2]["seconds"][0]})
    counts.update(seen=seen, written=len(samples))
    # Two runs may render one shard (a restarted task); each writes its own files, with the same samples.
    tag = f"{socket.gethostname()}.{os.getpid()}"
    partials = {suffix: out / f"{name}{suffix}.partial-{tag}" for suffix in (".tar", ".tsv", ".json")}
    with tarfile.open(partials[".tar"], "w") as tar:
        for j, (targets, mixture, meta) in enumerate(samples):
            key = f"fr-{name}-{j:04d}"
            for extension, data in zip(MEMBERS, (targets, mixture, json.dumps(meta).encode())):
                units.add_member(tar, f"{key}.{extension}", data)
    partials[".tsv"].write_text("\t".join(MANIFEST_COLUMNS) + "\n" + "".join(
        "\t".join([f"fr-{name}-{j:04d}", r["record"], r["lang"], str(r["seconds"])]) + "\n"
        for j, r in enumerate(rows)))
    partials[".json"].write_text(json.dumps(counts) + "\n")
    for suffix, partial in partials.items():  # the .json, the shard's "done" mark, last
        os.replace(partial, out / f"{name}{suffix}")
    return name, len(samples), seen


def tar_problems(path: Path, written: int) -> list[str]:
    """What the headers of a shard's tar show to be wrong (mode "r:" skips the audio): it cannot be read to its
    end, a sample has not exactly MEMBERS, or the samples are not `written`."""
    pieces: dict[str, list[str]] = {}
    try:
        with tarfile.open(path, mode="r:") as tar:
            for member in tar:
                key, _, extension = member.name.partition(".")
                pieces.setdefault(key, []).append(extension)
    except (tarfile.TarError, EOFError, OSError) as error:
        return [f"{path.name} cannot be read: {error}"]
    problems = [f"{path.name}: {key} has {sorted(found)}" for key, found in pieces.items()
                if sorted(found) != sorted(MEMBERS)]
    if len(pieces) != written:
        problems.append(f"{path.name}: {len(pieces)} samples, {written} written")
    return problems


def check_shards(names: list[str], out: Path, seed: int = SEED, min_active_s: float = MIN_ACTIVE_S
                 ) -> tuple[dict, list[str]]:
    """(totals, problems) of a finished production: see --check. Reads the headers of every tar."""
    made = made_with(seed, min_active_s)
    totals = {"shards": len(names), "seen": 0, "written": 0, "too_little_speech": 0, "cut_at_30_s": 0,
              "audio_seconds": 0.0, "speech_seconds": 0.0}
    problems = []
    for name in names:
        missing = [suffix for suffix in (".tar", ".tsv", ".json") if not (out / f"{name}{suffix}").exists()]
        if missing:
            problems.append(f"{name}: no {', '.join(missing)}")
            continue
        counts = json.loads((out / f"{name}.json").read_text())
        found = {key: counts.get(key) for key in made}
        if found != made:
            problems.append(f"{name}: made with {found}")
        if counts["written"] + counts["too_little_speech"] != counts["seen"]:
            problems.append(f"{name}: {counts}")
        problems += tar_problems(out / f"{name}.tar", counts["written"])
        for key in totals:
            if key != "shards":
                totals[key] += counts[key]
    problems += [f"{p.name} belongs to no input shard" for p in sorted(out.glob("*.tar")) if p.stem not in set(names)]
    return totals, problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fleurs", type=Path, required=True, help="directory with FLEURS-R's data-*.tar.gz")
    parser.add_argument("--noise", type=Path, help="directory with the noise shards (*.tar.gz); not for --check")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=32)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="check a finished production instead of producing")
    args = parser.parse_args(argv)
    if not 0 <= args.task < args.tasks:
        raise SystemExit("--task must be from 0 to --tasks - 1")
    inputs = sorted(args.fleurs.glob("data-*.tar.gz"))
    if not inputs:
        raise SystemExit(f"No data-*.tar.gz in {args.fleurs}")
    if args.check:
        totals, problems = check_shards([p.name.split(".")[0] for p in inputs], args.out)
        print(json.dumps({**totals, "audio_hours": round(totals["audio_seconds"] / 3600, 2),
                          "speech_hours": round(totals["speech_seconds"] / 3600, 2), "problems": problems[:20]},
                         indent=1))
        if problems:
            raise SystemExit(f"{len(problems)} problems")
        return 0
    if args.noise is None:
        raise SystemExit("producing needs --noise")
    args.out.mkdir(parents=True, exist_ok=True)
    noise = degrade.noise_shards(args.noise)
    jobs = [(s, args.out, SEED, MIN_ACTIVE_S, noise) for s in task_shards(inputs, args.task, args.tasks)]
    started, written = time.time(), 0
    with get_context("fork").Pool(args.processes) as pool:
        results = pool.imap_unordered(one_shard, jobs)
        for k in range(len(jobs)):
            name, n, seen = results.next(timeout=SHARD_TIMEOUT_S)  # a TimeoutError ends the run
            written += max(n, 0)
            print(f"{k + 1}/{len(jobs)} {name}: {'present' if n < 0 else f'{n} samples of {seen} utterances'}, "
                  f"{written} written, {time.time() - started:.0f} s", flush=True)
    done = "_done.json" if args.tasks == 1 else f"_done_{args.task:02d}of{args.tasks:02d}.json"
    (args.out / done).write_text(json.dumps({"shards": len(jobs), "samples_this_run": written,
                                             "seconds": round(time.time() - started)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
