"""Index the single-speaker corpora other than LibriTTS-R (CPU stage; decodes every utterance).

Input: --corpora DIR with one folder of tar.gz files per corpus. A member's name gives its speaker:

  vctk/data-*.tar.gz                              <any>/<speaker>/<file>_mic1.flac; other microphones are left out
  ears/data-*.tar.gz                              <speaker>/<file>.wav; files whose names start with vegetative,
                                                  nonverbal or melodic are left out
  expresso/data-*.tar.gz                          <a>/<b>/read/<speaker>/.../<file>.wav for read speech;
                                                  <a>/<b>/conversational/<pair>/<style>/<file>.wav for the stereo
                                                  conversations, of which those kept by --screen are indexed
  hifi-captain/<lang>/<voice>/<subset>/data-*.tar.gz   lang en-US or ja-JP, voice female or male, the subsets whose
                                                  names start with "train"; the speaker is the voice
  jvs_ver1/data-*.tar.gz                          <speaker>/parallel100/... and <speaker>/nonpara30/...
  jsut_ver1.1/**/data-*.tar.gz                    every file; one speaker
  bibleTTS/<language>/train/data-*.tar.gz         every file; one speaker per language

Members are .wav or .flac files at any sample rate (a name may carry a further suffix, as in <file>.wav.audio.wav).

Every kept utterance is mixed to mono, resampled to 24 kHz, set to an active level of -26 dBFS (peaks above 0.99
scaled down) and stored as int16. A conversation keeps its two channels, each levelled by itself.

* run: per tar, writes OUT/pcm/<corpus>/<name>.npy (the tar's kept audio, concatenated; conversations interleaved)
  and then OUT/rows/<corpus>/<name>.tsv (the tar's "done" mark), so a rerun resumes; then merges. <name> is the tar's
  whole path under --corpora, since tars of different languages, voices and subsets share file names.
* merge: stops when a tar has no files or no rows, when its PCM does not hold the samples of its rows, or when
  audio is listed twice. Writes OUT/summary.json and then OUT/index.tsv (columns: corpus, speaker, utt, kind, file,
  offset, length, channels), sorted by corpus, speaker and utterance. Both steps refuse a folder with an index.tsv:
  the production records the index it used, so a changed index goes to a new folder.

  python single/index_corpora.py --corpora CORPORA --screen WORK/expresso_screen.json --out WORK/corpora_index run
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import socket
import sys
import tarfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single import screen_expresso, units  # noqa: E402

SR = units.SR
TAR_TIMEOUT_S = 3600  # a worker killed by the system never returns its tar
FIELDS = ("corpus", "speaker", "utt", "kind", "file", "offset", "length", "channels")


def _speaker_vctk(name: str):
    parts = name.split("/")
    return parts[-2] if len(parts) >= 2 and "_mic1." in parts[-1] else None


def _speaker_ears(name: str):
    speaker, base = name.split("/")[0], name.split("/")[-1]
    return None if base.startswith(("vegetative", "nonverbal", "melodic")) else speaker


def _speaker_expresso(name: str):
    parts = name.split("/")
    return parts[3] if len(parts) > 4 and parts[2] == "read" else None


def _speaker_jvs(name: str):
    parts = name.split("/")
    return parts[0] if len(parts) > 1 and parts[1] in ("parallel100", "nonpara30") else None


def speaker_rule(corpus: str, tar: Path):
    """name -> the member's speaker, or None for a member that is left out."""
    if corpus == "vctk":
        return _speaker_vctk
    if corpus == "ears":
        return _speaker_ears
    if corpus == "expresso":
        return _speaker_expresso
    if corpus == "jvs":
        return _speaker_jvs
    if corpus.startswith("hfc_"):
        voice = tar.parent.parent.name
        return lambda name: voice
    if corpus == "jsut":
        return lambda name: "jsut"
    if corpus == "bible":
        language = tar.parent.parent.name
        return lambda name: language
    raise ValueError(corpus)


def tars(root: Path) -> list[tuple[str, Path]]:
    """(corpus, tar) of every input tar, in a fixed order."""
    out = [("vctk", p) for p in sorted((root / "vctk").glob("data-*.tar.gz"))]
    out += [("ears", p) for p in sorted((root / "ears").glob("data-*.tar.gz"))]
    out += [("expresso", p) for p in sorted((root / "expresso").glob("data-*.tar.gz"))]
    for lang, corpus in (("en-US", "hfc_en"), ("ja-JP", "hfc_ja")):
        for voice in ("female", "male"):
            for sub in sorted((root / "hifi-captain" / lang / voice).iterdir()):
                if sub.name.startswith("train"):
                    out += [(corpus, p) for p in sorted(sub.glob("data-*.tar.gz"))]
    out += [("jvs", p) for p in sorted((root / "jvs_ver1").glob("data-*.tar.gz"))]
    out += [("jsut", p) for p in sorted((root / "jsut_ver1.1").rglob("data-*.tar.gz"))]
    for lang in sorted(p for p in (root / "bibleTTS").iterdir() if p.is_dir()):
        out += [("bible", p) for p in sorted((lang / "train").glob("data-*.tar.gz"))]
    return out


def tar_name(path: Path, root: Path) -> str:
    """A tar's output name: its path under the corpora's root, so that no two tars share one."""
    relative = path.relative_to(root)
    return "_".join([*relative.parts[:-1], relative.name.removesuffix(".tar.gz")])


def check_names(jobs: list[tuple[str, Path]], root: Path) -> None:
    """Stop before any work when two tars of a corpus would write the same files."""
    taken: dict[tuple[str, str], Path] = {}
    for corpus, path in jobs:
        key = (corpus, tar_name(path, root))
        if key in taken:
            raise SystemExit(f"{corpus}: {taken[key]} and {path} would both be {key[1]}")
        taken[key] = path


def temporary(path: Path) -> Path:
    """A name beside `path` that no other process uses, on this or another host; os.replace then gives its own."""
    return path.with_name(f"{path.name}.partial-{socket.gethostname()}.{os.getpid()}")


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def one_tar(job: tuple) -> int:
    import soundfile
    import torch
    import torchaudio

    corpus, path, root, out, conversations = job
    name = tar_name(path, root)
    rows_path = out / "rows" / corpus / f"{name}.tsv"
    if rows_path.exists():
        return 0
    speaker_of = speaker_rule(corpus, path)
    pieces, rows, offset = [], [], 0
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith((".wav", ".flac")):
                continue
            conversation = corpus == "expresso" and "/conversational/" in member.name
            if conversation:
                if member.name not in conversations:
                    continue
                speaker = member.name.split("/")[3]  # the pair, e.g. ex04-ex01; the channels are its two sides
            else:
                speaker = speaker_of(member.name)
                if speaker is None:
                    continue
            x, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            if not conversation:
                x = x.mean(1, keepdims=True)
            y = torch.from_numpy(x.T.copy())
            if rate != SR:
                y = torchaudio.functional.resample(y, rate, SR)
            y = np.stack([units.level_capped(c) for c in y.numpy()], 1)  # [N, channels]
            pcm = np.round(np.clip(y, -1, 32767 / 32768) * 32768).astype(np.int16)
            rows.append({"corpus": corpus if not conversation else "expresso_conv", "speaker": speaker,
                         "utt": member.name.split(".wav")[0].split(".flac")[0], "kind": "conversation" if conversation
                         else "read", "file": f"pcm/{corpus}/{name}.npy", "offset": offset, "length": len(pcm),
                         "channels": pcm.shape[1]})
            pieces.append(pcm.reshape(-1))
            offset += pcm.size
    pcm_path = out / "pcm" / corpus / f"{name}.npy"
    pcm_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temporary(pcm_path)
    with open(tmp, "wb") as f:  # given a name, np.save would add .npy to it
        np.save(f, np.concatenate(pieces) if pieces else np.zeros(0, np.int16))
    os.replace(tmp, pcm_path)
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temporary(rows_path)
    write_rows(tmp, rows)
    os.replace(tmp, rows_path)
    return len(rows)


def collect(jobs: list[tuple[str, Path]], out: Path, root: Path) -> list[dict]:
    """The rows of every tar. Each tar must have its own row and PCM file and at least one row, no audio may be
    listed twice, and the PCM must hold exactly the samples of the rows (read from its header)."""
    check_names(jobs, root)
    rows, seen = [], set()
    for corpus, path in jobs:
        name = tar_name(path, root)
        rows_path, pcm_path = out / "rows" / corpus / f"{name}.tsv", out / "pcm" / corpus / f"{name}.npy"
        for p in (rows_path, pcm_path):
            if not p.exists():
                raise SystemExit(f"missing {p}")
        with open(rows_path) as f:
            found = list(csv.DictReader(f, delimiter="\t"))
        if not found:
            raise SystemExit(f"{path}: no rows in {rows_path}: the tar is damaged, or the corpus's rules leave out "
                             f"all its members")
        for r in found:
            place = (r["file"], r["offset"])
            if place in seen or r["file"] != f"pcm/{corpus}/{name}.npy":
                raise SystemExit(f"{path}: {place} is listed twice or belongs to another tar")
            seen.add(place)
        try:
            size = np.load(pcm_path, mmap_mode="r").size
        except (ValueError, EOFError, OSError) as error:
            raise SystemExit(f"{path}: {pcm_path} cannot be read: {error}") from None
        wanted = sum(int(r["length"]) * int(r["channels"]) for r in found)
        if size != wanted:
            raise SystemExit(f"{path}: {pcm_path} has {size} samples, its rows {wanted}")
        rows += found
    return rows


def refuse_existing(out: Path) -> None:
    if (out / "index.tsv").exists():
        raise SystemExit(f"{out} already has an index: build a changed one in a new folder")


def merge(out: Path, jobs: list[tuple[str, Path]], root: Path) -> None:
    """index.tsv and summary.json from the rows of every tar. index.tsv, which the production reads and which
    closes the folder, gets its name last."""
    refuse_existing(out)
    rows = collect(jobs, out, root)
    rows.sort(key=lambda r: (r["corpus"], r["speaker"], r["utt"]))
    hours, speakers, files = defaultdict(float), defaultdict(set), defaultdict(set)
    for r in rows:
        hours[r["corpus"]] += int(r["length"]) / SR / 3600
        speakers[r["corpus"]].add(r["speaker"])
        files[r["corpus"]].add(r["file"])
    summary = {c: {"speakers": len(speakers[c]), "tars": len(files[c]), "hours": round(hours[c], 2),
                   "utterances": sum(1 for r in rows if r["corpus"] == c)} for c in sorted(hours)}
    index_path, summary_path = out / "index.tsv", out / "summary.json"
    index_tmp, summary_tmp = temporary(index_path), temporary(summary_path)
    write_rows(index_tmp, rows)
    summary_tmp.write_text(json.dumps(summary, indent=1))
    os.replace(summary_tmp, summary_path)
    os.replace(index_tmp, index_path)
    print(json.dumps(summary, indent=1))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("run", "merge"))
    parser.add_argument("--corpora", type=Path, required=True, help="directory with one folder of tars per corpus")
    parser.add_argument("--screen", type=Path, help="run: the report of single/screen_expresso.py")
    parser.add_argument("--out", type=Path, required=True, help="the index directory")
    parser.add_argument("--processes", type=int, default=32)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = tars(args.corpora)
    if args.step == "merge":
        merge(args.out, jobs, args.corpora)
        return 0
    if args.screen is None:
        raise SystemExit("run needs --screen")
    refuse_existing(args.out)
    check_names(jobs, args.corpora)
    conversations = screen_expresso.kept(json.loads(args.screen.read_text()))
    print("tars", len(jobs), "conversations kept", len(conversations), flush=True)
    done = 0
    with Pool(args.processes) as pool:
        results = pool.imap_unordered(one_tar, [(c, p, args.corpora, args.out, conversations) for c, p in jobs])
        for k in range(len(jobs)):
            done += results.next(timeout=TAR_TIMEOUT_S)  # a TimeoutError ends the run before the merge
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} tars, {done} utterances", flush=True)
    merge(args.out, jobs, args.corpora)
    return 0


if __name__ == "__main__":
    sys.exit(main())
