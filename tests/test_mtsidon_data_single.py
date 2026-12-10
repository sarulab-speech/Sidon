"""Tests of MT-Sidon's single-speaker data pipeline (scripts/mtsidon/data/single) on synthetic audio only.

Small synthetic corpora (tar.gz files in the layouts the index reads), a hand-written LibriTTS-R index with its PCM
cache, FLEURS-R-like shards and one noise shard stand in for the real data. The stage tests replace the degradation
chain by a stub, so they need neither pyroomacoustics nor an mp3 encoder; the tests of the chain itself are skipped
when the producer's degradations cannot be loaded, and those that apply the mp3 step when torchaudio cannot encode
mp3.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "dialoguesidon2" / "data"))
sys.path.insert(0, str(SCRIPTS / "mtsidon" / "data"))

from single import degrade, index_corpora as ic, pause_types, screen_expresso as se, units  # noqa: E402
from single import produce_monologues as pm, produce_utterances as pu  # noqa: E402

try:
    from sidon.mtsidon.data import decode_rendered as LOADER  # noqa: E402  (the training loader's record reader)
    NO_LOADER = None
except Exception as error:  # sidon is not on the path, or its dependencies are missing: decode_record's own copy
    LOADER, NO_LOADER = None, f"{type(error).__name__}: {error}"

try:
    from producer import degradations as _dg  # noqa: E402,F401
    CHAIN = None
except Exception as error:  # pyroomacoustics, or its C++ runtime
    CHAIN = f"{type(error).__name__}: {error}"

SR = units.SR
SOURCES = sorted(set(pm.SOURCES.values()))
LIBRI_COLUMNS = ["utt", "speaker", "chapter", "para", "sent", "subset", "tar", "member", "samples", "trim_start",
                 "length", "pcm_offset", "active_db", "peak", "runs", "usable"]


# ---- fixtures --------------------------------------------------------------------------------------------------

def speech(rng: np.random.Generator, seconds: float, rate: int = SR, level: float = 0.2) -> np.ndarray:
    """Noise bursts of 0.3-0.8 s separated by pauses of 0.1-0.3 s: speech for an energy detector."""
    n = int(seconds * rate)
    x = np.zeros(n, np.float32)
    t = int(0.05 * rate)
    while t < n - int(0.1 * rate):
        d = min(int(rng.uniform(0.3, 0.8) * rate), n - int(0.05 * rate) - t)
        x[t:t + d] = level * rng.standard_normal(d)
        t += d + int(rng.uniform(0.1, 0.3) * rate)
    return x


def faded(x: np.ndarray, rate: int, seconds: float = 0.3) -> np.ndarray:
    """x with quadratic fades at both ends, as a gate that opens before and closes after the speech."""
    n = int(seconds * rate)
    ramp = np.linspace(0, 1, n, dtype=np.float32) ** 2
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def audio_bytes(x: np.ndarray, rate: int, kind: str = "WAV") -> bytes:
    stream = io.BytesIO()
    soundfile.write(stream, x, rate, format=kind, subtype="PCM_16")
    return stream.getvalue()


def write_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            units.add_member(tar, name, data)


def conversation(rng: np.random.Generator, kind: str) -> np.ndarray:
    """A stereo 48 kHz file of 8 s. "clean": the speakers alternate behind faded gates. "bleed": both gates are open
    and channel 0 carries channel 1. "cut": channel 0's gate closes inside loud speech."""
    rate, n = 48000, 8 * 48000
    x = np.zeros((n, 2), np.float32)
    if kind == "clean":
        x[: 3 * rate, 0] = faded(0.2 * rng.standard_normal(3 * rate).astype(np.float32), rate)
        x[4 * rate: 7 * rate, 1] = faded(0.2 * rng.standard_normal(3 * rate).astype(np.float32), rate)
    elif kind == "bleed":
        other = faded(0.2 * rng.standard_normal(4 * rate).astype(np.float32), rate)
        x[: 4 * rate, 1] = other
        x[: 4 * rate, 0] = faded(0.2 * rng.standard_normal(4 * rate).astype(np.float32), rate) + 0.5 * other
    else:
        x[: 3 * rate, 0] = 0.2 * rng.standard_normal(3 * rate)
        x[rate: rate + rate // 5, 0] = 0.0
    return x


def make_corpora(root: Path, rng: np.random.Generator) -> dict[str, str]:
    """The seven corpora in the layout single/index_corpora.py reads; returns Expresso's conversation members.
    Utterances last 12 s, so that every speaker has speech for a sample wherever the drawn pauses put it."""
    def wav(seconds: float = 12.0, rate: int = SR) -> bytes:
        return audio_bytes(speech(rng, seconds, rate), rate)

    write_tar(root / "vctk" / "data-00000.tar.gz", {
        "wav48_silence_trimmed/p225/p225_001_mic1.flac": audio_bytes(speech(rng, 12.0, 48000), 48000, "FLAC"),
        "wav48_silence_trimmed/p225/p225_001_mic2.flac": audio_bytes(speech(rng, 12.0, 48000), 48000, "FLAC"),
        "wav48_silence_trimmed/p226/p226_001_mic1.flac": audio_bytes(speech(rng, 12.0, 48000), 48000, "FLAC")})
    write_tar(root / "ears" / "data-00000.tar.gz", {
        "p001/emo_adoration_freeform.wav.audio.wav": wav(), "p001/nonverbal_cough.wav.audio.wav": wav(),
        "p002/rainbow_01_regular.wav.audio.wav": wav()})
    names = {kind: f"expresso/audio_48khz/conversational/ex01-ex02/default/ex01-ex02_default_00{k}.wav.audio.wav"
             for k, kind in enumerate(("clean", "bleed", "cut"), 1)}
    write_tar(root / "expresso" / "data-00000.tar.gz", {
        "expresso/audio_48khz/read/ex01/confused/base/ex01_confused_00001.wav.audio.wav": wav(),
        "expresso/audio_48khz/read/ex03/happy/base/ex03_happy_00001.wav.audio.wav": wav(),
        **{name: audio_bytes(conversation(rng, kind), 48000) for kind, name in names.items()}})
    for lang in ("en-US", "ja-JP"):
        for voice in ("female", "male"):
            base = root / "hifi-captain" / lang / voice
            write_tar(base / "train_parallel" / "data-00000.tar.gz", {"Seikatsu01_A-A__000010.wav.audio.wav": wav()})
            write_tar(base / "dev" / "data-00000.tar.gz", {"Seikatsu01_A-A__009999.wav.audio.wav": wav()})
    write_tar(root / "jvs_ver1" / "data-00000.tar.gz", {
        "jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav.audio.wav": wav(),
        "jvs001/nonpara30/wav24kHz16bit/BASIC5000_0025.wav.audio.wav": wav(),
        "jvs001/whisper10/wav24kHz16bit/BASIC5000_0001.wav.audio.wav": wav()})
    write_tar(root / "jsut_ver1.1" / "basic5000" / "data-00000.tar.gz", {
        "basic5000/wav/BASIC5000_0001.wav.audio.wav": wav(), "basic5000/wav/BASIC5000_0002.wav.audio.wav": wav()})
    for language in ("ewe", "hausa"):  # two languages whose tars share a file name
        write_tar(root / "bibleTTS" / language / "train" / "data-00000.tar.gz", {
            "1CH/1CH_001_Verse_006.wav.audio.wav": wav()})
        write_tar(root / "bibleTTS" / language / "dev" / "data-00000.tar.gz", {"1CH/1CH_002.wav.audio.wav": wav()})
    return names


def make_corpora_index(work: Path, rng: np.random.Generator) -> tuple[Path, Path, dict[str, str]]:
    """(corpora root, index folder, conversation members): the screen and the index, run through their CLIs."""
    root, out, report = work / "corpora", work / "corpora_index", work / "expresso_screen.json"
    names = make_corpora(root, rng)
    se.main(["--expresso", str(root / "expresso"), "--out", str(report), "--processes", "1"])
    ic.main(["run", "--corpora", str(root), "--screen", str(report), "--out", str(out), "--processes", "2"])
    return root, out, names


def make_libritts_index(out: Path, rng: np.random.Generator) -> None:
    """index.tsv and the PCM cache as sim/index_libritts.py writes them: two speakers, one row not usable."""
    rows, pcm, offset = [], [], 0
    for speaker, chapter in (("11", "101"), ("12", "201")):
        for sent in range(3):
            x = np.round(speech(rng, 8.0) * 32767).astype(np.int16)
            usable = "0" if (speaker, sent) == ("12", 2) else "1"
            rows.append({"utt": f"{speaker}_{chapter}_000001_{sent:06d}", "speaker": speaker, "chapter": chapter,
                         "para": "1", "sent": str(sent), "subset": "train-clean-100", "tar": "0", "member": "-",
                         "samples": str(len(x)), "trim_start": "0", "length": str(len(x)), "pcm_offset": str(offset),
                         "active_db": "-20.0", "peak": "20000", "runs": "NA", "usable": usable})
            pcm.append(x)
            offset += len(x)
    (out / "pcm" / "train-clean-100").mkdir(parents=True)
    np.save(out / "pcm" / "train-clean-100" / "data-00000.npy", np.concatenate(pcm))
    (out / "index.tsv").write_text("\t".join(LIBRI_COLUMNS) + "\n" + "".join(
        "\t".join(row[c] for c in LIBRI_COLUMNS) + "\n" for row in rows))


def make_noise(root: Path, rng: np.random.Generator) -> None:
    members = {f"noise_{k:02d}.flac": audio_bytes(0.05 * rng.standard_normal((SR, 2)).astype(np.float32), SR, "FLAC")
               for k in range(24)}
    write_tar(root / "noise-00000.tar.gz", members)


def stub_chain(track: np.ndarray, seed: int, shards: list) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stands in for degrade.degrade_24k: the peak-normalised track, and the same with seeded noise."""
    rng = np.random.default_rng(seed)
    clean = (track / np.abs(track).max() * 0.9).astype(np.float32)
    return clean, (clean + 0.01 * rng.standard_normal(len(track))).astype(np.float32), ["noise"]


def read_tar(path: Path) -> dict[str, dict[str, bytes]]:
    return dict(pm.read_samples(path))


def decode_record(sample: dict[str, bytes], slots: int = 4) -> dict:
    """A record as the training reads it (sidon.mtsidon.data.decode_rendered when it can be imported, else the same
    steps here): the targets in the first of `slots` rows, the mixture, and which rows hold a speaker and an active
    one. Lengths are cut to whole 20 ms frames."""
    if LOADER is not None:
        record = LOADER({"__key__": "sample", **sample}, slots)
        return {"input_wav": record["input_wav.pth"], "noisy_mixture": record["noisy_mixture.pth"],
                "present": record["present.pth"], "active": record["active.pth"],
                "meta": json.loads(sample["meta.json"])}
    targets, rate = soundfile.read(io.BytesIO(sample["targets.flac"]), dtype="float32", always_2d=True)
    mixture, mixture_rate = soundfile.read(io.BytesIO(sample["mixture.flac"]), dtype="float32")
    meta = json.loads(sample["meta.json"])
    if rate != 24000 or mixture_rate != 24000 or targets.shape[1] > slots:
        raise ValueError("expected 24 kHz and at most `slots` targets")
    length = min(len(targets), len(mixture)) // 480 * 480
    count = targets.shape[1]
    wav = torch.zeros(slots, length)
    wav[:count] = torch.from_numpy(targets[:length].T.copy())
    present, active = torch.zeros(slots, dtype=torch.bool), torch.zeros(slots, dtype=torch.bool)
    present[:count] = True
    active[:count] = torch.tensor([bool(a) for a in meta["active"]])
    return {"input_wav": wav, "noisy_mixture": torch.from_numpy(mixture[:length].copy()), "present": present,
            "active": active, "meta": meta}


def side_of(lengths: list[float], seed: int = 0) -> units.Side:
    """A side whose units have these lengths, 0.5 s apart; the audio is a ramp, so every sample is distinct."""
    spans, position = [], 0
    for length in lengths:
        n = int(length * SR)
        spans.append((position, position + n))
        position += n + SR // 2
    audio = np.linspace(0.1, 0.9, position, dtype=np.float32)
    return units.Side(audio, np.array(spans, np.int64), np.random.default_rng(seed))


_SHARED: dict = {}


def shared() -> dict:
    """A temporary folder with both indexes and a noise shard, built once for the module."""
    if "tmp" not in _SHARED:
        tmp = tempfile.TemporaryDirectory()
        work = Path(tmp.name)
        rng = np.random.default_rng(7)
        corpora, corpora_index, conversations = make_corpora_index(work, rng)
        make_libritts_index(work / "libritts_index", rng)
        make_noise(work / "noise", rng)
        _SHARED.update(tmp=tmp, work=work, corpora=corpora, corpora_index=corpora_index, conversations=conversations,
                       libritts_index=work / "libritts_index")
    return _SHARED


def setUpModule():
    # The stages fork their workers. A forked worker of a process whose PyTorch has started a thread pool can wait
    # forever in its first PyTorch call, so the tests run PyTorch with one thread, as the stage script does
    # (run/env.sh sets OMP_NUM_THREADS=1).
    _SHARED["threads"] = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_SHARED.pop("threads"))
    if _SHARED:
        _SHARED.pop("tmp").cleanup()


class Fixture(unittest.TestCase):
    """Gives a test class the shared folder; a class writes only into folders of its own below `work`."""

    @classmethod
    def setUpClass(cls):
        found = shared()
        cls.work, cls.corpora, cls.corpora_index = found["work"], found["corpora"], found["corpora_index"]
        cls.conversations, cls.libritts_index = found["conversations"], found["libritts_index"]

    def index_rows(self) -> list[dict]:
        lines = (self.corpora_index / "index.tsv").read_text().splitlines()
        return [dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]

    def cli(self, *extra: str) -> list[str]:
        return ["--libritts-index", str(self.libritts_index), "--corpora-index", str(self.corpora_index), *extra]


# ---- the Expresso screen and the index -------------------------------------------------------------------------

class ScreenTests(Fixture):
    def test_only_the_cleanly_gated_conversation_is_kept(self):
        report = json.loads((self.work / "expresso_screen.json").read_text())
        files = {f["name"]: f for tar in report["tars"] for f in tar["files"]}
        self.assertEqual(set(files), set(self.conversations.values()))
        self.assertEqual(se.kept(report), {self.conversations["clean"]})
        self.assertGreater(files[self.conversations["bleed"]]["rho_both_open"], 0.3)
        self.assertGreater(files[self.conversations["cut"]]["edges"][0]["cut_share"], se.EDGE_MAX)
        clean = files[self.conversations["clean"]]
        self.assertTrue(all((e["cut_share"] or 0) == 0 and (e["onset_share"] or 0) == 0 for e in clean["edges"]))
        self.assertTrue(all(0.5 < share < 0.7 for share in clean["zero_share"]))

    def test_a_correlation_that_cannot_be_measured_passes(self):
        entry = {"name": "a", "rho_both_open": float("nan"), "edges": [{"cut_share": None, "onset_share": None}] * 2}
        self.assertEqual(se.kept({"tars": [{"files": [entry, dict(entry, name="b", rho_both_open=0.05)]}]}), {"a"})


class IndexTests(Fixture):
    def test_the_rules_choose_the_members_and_their_speakers(self):
        found = {}
        for row in self.index_rows():
            found.setdefault(row["corpus"], set()).add((row["speaker"], row["utt"].split("/")[-1], row["kind"]))
        self.assertEqual(found["vctk"], {("p225", "p225_001_mic1", "read"), ("p226", "p226_001_mic1", "read")})
        self.assertEqual(found["ears"], {("p001", "emo_adoration_freeform", "read"),
                                         ("p002", "rainbow_01_regular", "read")})
        self.assertEqual({s for s, _, _ in found["expresso"]}, {"ex01", "ex03"})
        self.assertEqual(found["expresso_conv"], {("ex01-ex02", "ex01-ex02_default_001", "conversation")})
        self.assertEqual({s for s, _, _ in found["hfc_en"]}, {"female", "male"})
        self.assertEqual({u for _, u, _ in found["hfc_ja"]}, {"Seikatsu01_A-A__000010"})  # no dev subset
        self.assertEqual({u for _, u, _ in found["jvs"]}, {"VOICEACTRESS100_001", "BASIC5000_0025"})
        self.assertEqual(found["jsut"], {("jsut", "BASIC5000_0001", "read"), ("jsut", "BASIC5000_0002", "read")})
        self.assertEqual(found["bible"], {("ewe", "1CH_001_Verse_006", "read"), ("hausa", "1CH_001_Verse_006", "read")})

    def test_rows_are_sorted_and_address_levelled_audio(self):
        rows = self.index_rows()
        self.assertEqual(rows, sorted(rows, key=lambda r: (r["corpus"], r["speaker"], r["utt"])))
        self.assertEqual(len({(r["file"], r["offset"]) for r in rows}), len(rows))
        for row in rows:
            data = np.load(self.corpora_index / row["file"], mmap_mode="r")
            channels, n = int(row["channels"]), int(row["length"])
            x = np.asarray(data[int(row["offset"]): int(row["offset"]) + n * channels], np.float32) / 32768
            self.assertEqual(channels, 2 if row["kind"] == "conversation" else 1)
            for channel in x.reshape(n, channels).T:
                self.assertLessEqual(float(np.abs(channel).max()), 0.99 + 1e-3)
                frames = channel[: len(channel) // 240 * 240].reshape(-1, 240).astype(np.float64)
                db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
                active = db > max(np.percentile(db, 95) - 30, -55)
                self.assertAlmostEqual(10 * np.log10((frames[active] ** 2).mean()), units.LEVEL_DBFS, delta=0.2)
        vctk = next(r for r in rows if r["corpus"] == "vctk")
        self.assertAlmostEqual(int(vctk["length"]) / SR, 12.0, delta=0.01)  # 48 kHz in, 24 kHz stored

    def test_every_tar_has_its_own_name_and_an_index_closes_its_folder(self):
        jobs = ic.tars(self.corpora)
        names = [(corpus, ic.tar_name(path, self.corpora)) for corpus, path in jobs]
        self.assertEqual(len(set(names)), len(names))
        self.assertIn(("bible", "bibleTTS_ewe_train_data-00000"), names)
        self.assertNotIn("dev", " ".join(name for _, name in names))
        summary = json.loads((self.corpora_index / "summary.json").read_text())
        self.assertEqual(summary["bible"], {"speakers": 2, "tars": 2, "hours": summary["bible"]["hours"],
                                            "utterances": 2})
        with self.assertRaises(SystemExit):
            ic.merge(self.corpora_index, jobs, self.corpora)
        with self.assertRaises(SystemExit):
            ic.check_names(jobs + [jobs[0]], self.corpora)

    def test_missing_rows_and_other_pcm_stop_the_merge(self):
        jobs = ic.tars(self.corpora)
        copy = self.work / "index_copy"
        shutil.copytree(self.corpora_index, copy)
        (copy / "index.tsv").unlink()
        self.assertEqual(len(ic.collect(jobs, copy, self.corpora)), len(self.index_rows()))
        pcm = copy / "pcm" / "jsut" / "jsut_ver1.1_basic5000_data-00000.npy"
        np.save(pcm, np.load(pcm)[:-1])
        with self.assertRaisesRegex(SystemExit, "samples"):
            ic.collect(jobs, copy, self.corpora)
        (copy / "rows" / "vctk" / "vctk_data-00000.tsv").unlink()
        with self.assertRaisesRegex(SystemExit, "missing"):
            ic.collect(jobs, copy, self.corpora)


# ---- the work list, the types and the plans --------------------------------------------------------------------

class WorkListTests(Fixture):
    def test_ranges_cover_every_utterance_once(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            seconds = list(rng.uniform(0.5, 40, int(rng.integers(1, 60))))
            ranges = pm.chunk_ranges(seconds)
            self.assertEqual([i for a, b in ranges for i in range(a, b)], list(range(len(seconds))))
            for a, b in ranges[:-1]:
                self.assertGreaterEqual(sum(seconds[a:b]), pm.CHUNK_S)
            if len(ranges) > 1:
                self.assertGreaterEqual(sum(seconds[ranges[-1][0]:]), pm.MIN_CHUNK_S)

    def test_every_chunk_is_in_one_block_per_pass_and_one_task(self):
        chunks = pm.work_list(pm.Speakers(self.libritts_index, self.corpora_index))
        self.assertEqual({pm.SOURCES[c["corpus"]] for c in chunks}, set(SOURCES))
        self.assertEqual(sum(c["corpus"] == "expresso_conv" for c in chunks), 2)  # two channels of one file
        self.assertEqual([c["stop"] for c in chunks if c["corpus"] == "libritts"], [3, 2])  # the usable rows
        passes = {source: 1 + (source in ("vctk", "jsut")) for source in SOURCES}
        every = pm.blocks(chunks, passes, size=2)
        self.assertEqual(every, pm.blocks(chunks, passes, size=2))
        keys = [pm.chunk_key(c) for _, _, found in every for c in found]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(len(keys), sum(passes[pm.SOURCES[c["corpus"]]] for c in chunks))
        self.assertTrue(all(len(found) <= 2 and name.startswith(f"{source}-p") for source, name, found in every))
        once = [b for b in pm.blocks(chunks, {s: 1 for s in SOURCES}, size=2)]
        self.assertEqual([b for b in every if "-p00-" in b[1]], once)  # a further pass leaves the first as it is
        tasks = [pm.task_blocks(every, t, 3) for t in range(3)]
        self.assertEqual(sorted(name for found in tasks for _, name, _ in found), sorted(name for _, name, _ in every))

    def test_passes_and_minimum_samples_name_the_sources(self):
        self.assertEqual(set(pm.PASSES), set(SOURCES))
        self.assertEqual(set(pm.MIN_SAMPLES), set(SOURCES))


class TypeTests(unittest.TestCase):
    def test_the_shipped_table_gives_seeded_types_from_both_origins(self):
        table = pause_types.load()
        self.assertEqual(len(table["types"]["weight"]), 5900)
        self.assertEqual(sorted(table["profiles"]), ["ami", "calls", "fastmss_callhome"])
        seen = set()
        for seed in range(40):
            conv = pause_types.draw_type(np.random.default_rng(seed), table)
            again = pause_types.draw_type(np.random.default_rng(seed), table)
            self.assertEqual(conv, again)
            self.assertIn(conv["unit_gap_s"], pause_types.UNIT_GAPS_S)
            self.assertIn(conv["inner_pause_s"], pause_types.INNER_PAUSES_S)
            self.assertIn(conv["max_unit_s"], pause_types.MAX_UNITS_S)
            q = conv["pause_s"]["q"]
            self.assertEqual(len(q), 1001)
            self.assertTrue(all(b >= a >= 0 for a, b in zip(q, q[1:])))
            self.assertLessEqual(q[-1], 100.0)
            seen.add(conv["params"]["source"])
        self.assertEqual(seen, {"broad", "calibrated"})

    def test_a_table_without_listed_types_draws_broad_ones(self):
        table = dict(pause_types.load(), types={field: [] for field in (*pause_types.FIELDS, "weight")})
        conv = pause_types.draw_type(np.random.default_rng(3), table)
        self.assertEqual(conv["params"]["source"], "broad")
        self.assertTrue(pause_types.PAUSE_MEAN_S[0] <= conv["params"]["pause_mean_s"] <= pause_types.PAUSE_MEAN_S[1])

    def test_a_table_with_uneven_columns_is_refused(self):
        table = json.loads(pause_types.TABLE.read_text())
        table["types"]["weight"] = table["types"]["weight"][:-1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "types.json"
            path.write_text(json.dumps(table))
            with self.assertRaises(ValueError):
                pause_types.load(path)


class PlanTests(unittest.TestCase):
    TABLE = {"n": 0, "q": [0.2, 0.4, 0.6]}

    def records(self, lengths, seed=0):
        side = side_of(lengths, seed)
        return side, pm.plan_records(side, self.TABLE, np.random.default_rng(seed))

    def test_every_unit_counts_once_and_the_last_record_is_filled(self):
        lengths = [7.0, 11.0, 5.0, 9.0] * 8  # 256 s: three records
        side, records = self.records(lengths)
        self.assertGreaterEqual(len(records), 3)
        counted = [span for plan, n in records for span in plan["spurts"][:n]]
        self.assertAlmostEqual(sum(b - a for a, b in counted), sum(lengths), places=3)
        first = [unit for plan, n in records for (unit, offset) in plan["units"][:n] if offset == 0.0]
        self.assertEqual(sorted(first), list(range(len(lengths))))
        for plan, n in records:
            self.assertTrue(all(0 <= a < b <= pm.WINDOW_S + 1e-9 for a, b in plan["spurts"]))
            self.assertTrue(all(b2 >= a1 for (_, a1), (b2, _) in zip(plan["spurts"], plan["spurts"][1:])))
        self.assertLessEqual(records[0][0]["spurts"][0][0], pm.LEAD_S)
        last, n = records[-1]
        if last["spurts"][n - 1][1] < pm.WINDOW_S - 1:  # room after the last unit: repeats fill the record
            self.assertGreater(len(last["spurts"]), n)
            self.assertGreater(last["spurts"][-1][1], pm.WINDOW_S - 1)

    def test_a_small_side_is_not_repeated(self):
        _, records = self.records([5.0, 6.0, 7.0])
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0][0]["spurts"]), records[0][1])
        self.assertEqual(pm.plan_records(side_of([]), self.TABLE, np.random.default_rng(0)), [])

    def test_a_unit_cut_by_the_record_continues_without_a_gap(self):
        side, records = self.records([150.0, 30.0], seed=1)
        tracks = [units.render_track(plan, side) for plan, _ in records]
        self.assertTrue(all(len(track) == pm.WINDOW_S * SR for track in tracks))
        for (plan, _), (after, _) in zip(records, records[1:]):
            if plan["spurts"][-1][1] >= pm.WINDOW_S and plan["units"][-1][0] == after["units"][0][0]:
                unit, offset = after["units"][0]
                self.assertAlmostEqual(offset, pm.WINDOW_S - plan["spurts"][-1][0] + plan["units"][-1][1], places=6)
                self.assertEqual(after["spurts"][0][0], 0.0)
                break
        else:
            self.fail("no unit was carried into the next record")
        long_unit = next(i for i, (a, b) in enumerate(side.units) if b - a == 150 * SR)
        placed = sum(b - a for plan, n in records for (a, b), (unit, _) in zip(plan["spurts"][:n], plan["units"][:n])
                     if unit == long_unit)
        self.assertAlmostEqual(placed, 150.0, places=3)

    def test_a_type_is_kept_with_the_inverse_of_its_records(self):
        calls = []

        def fixed_type(rng, table):
            calls.append(1)
            return {"params": {}, "unit_gap_s": 0.3, "inner_pause_s": None, "max_unit_s": 15.0, "pause_s": self.TABLE}

        rng = np.random.default_rng(5)
        data = [speech(rng, 20.0) for _ in range(12)]  # 240 s: three records, so about three draws per chunk
        with mock.patch.object(pause_types, "draw_type", fixed_type):
            draws = [pm.draw_type(data, "s", np.random.default_rng(seed), {})[4] for seed in range(30)]
        self.assertEqual(sum(draws), len(calls))
        self.assertGreater(max(draws), 1)
        self.assertLess(np.mean(draws), 6)


# ---- records and stages, with the degradation chain replaced by a stub -------------------------------------------

class RecordTests(Fixture):
    def setUp(self):
        patcher = mock.patch.object(degrade, "degrade_24k", stub_chain)
        patcher.start()
        self.addCleanup(patcher.stop)
        pm._STATE.update(speakers=pm.Speakers(self.libritts_index, self.corpora_index), types=pause_types.load(),
                         noise=[])
        self.chunks = [dict(c, **{"pass": 0}) for c in pm.work_list(pm._STATE["speakers"])]

    @unittest.skipIf(LOADER is None, f"sidon.mtsidon.data cannot be imported: {NO_LOADER}")
    def test_the_training_loader_reads_a_sample(self):
        # decode_record falls back to its own copy without the loader; this test names the loader itself.
        samples, _ = pm.render_chunk((self.chunks[0], pm.SEED, pm.MIN_ACTIVE_S))
        targets, mixture, meta = samples[0]
        record = LOADER({"__key__": "sample", "targets.flac": targets, "mixture.flac": mixture,
                         "meta.json": json.dumps(meta).encode()}, 4)
        self.assertEqual(tuple(record["input_wav.pth"].shape), (4, 30 * SR))
        self.assertEqual(tuple(record["noisy_mixture.pth"].shape), (30 * SR,))
        self.assertEqual(record["input_wav_lens.pth"].tolist(), [30 * SR])
        self.assertEqual(record["present.pth"].tolist(), [True, False, False, False])
        self.assertEqual(record["active.pth"].tolist(), [True, False, False, False])
        self.assertTrue(record["input_wav.pth"][0].any() and not record["input_wav.pth"][1:].any())

    def test_a_record_has_three_members_that_a_loader_can_read(self):
        for chunk in self.chunks:
            samples, stats = pm.render_chunk((chunk, pm.SEED, pm.MIN_ACTIVE_S))
            self.assertGreaterEqual(len(samples), 1, chunk)
            self.assertEqual(stats["samples"], len(samples))
            self.assertAlmostEqual(stats["placed_seconds"], stats["unit_seconds"], places=3)
            self.assertEqual(stats["utterances_without_unit"], 0)
            for targets, mixture, meta in samples:
                record = decode_record({"targets.flac": targets, "mixture.flac": mixture,
                                        "meta.json": json.dumps(meta).encode()})
                self.assertEqual(tuple(record["input_wav"].shape), (4, 30 * SR))
                self.assertEqual(tuple(record["noisy_mixture"].shape), (30 * SR,))
                self.assertEqual(record["present"].tolist(), [True, False, False, False])
                self.assertEqual(record["active"].tolist(), [True, False, False, False])
                self.assertTrue(torch.isfinite(record["input_wav"]).all())
                self.assertTrue(torch.isfinite(record["noisy_mixture"]).all())
                self.assertFalse(record["input_wav"][1:].any())
                self.assertLessEqual(float(record["noisy_mixture"].abs().max()), 0.99 + 1e-3)
                info = soundfile.info(io.BytesIO(targets))
                self.assertEqual((info.samplerate, info.channels, info.subtype, info.frames),
                                 (SR, 1, "PCM_16", 30 * SR))
                self.assertEqual((meta["n"], meta["active"], meta["timing"]), (1, [True], "full-coverage"))
                self.assertGreaterEqual(meta["seconds"][0], pm.MIN_ACTIVE_S)
                self.assertEqual(meta["chunk"], pm.chunk_key(chunk))
                self.assertEqual(meta["speakers"][0].split(":")[0], chunk["corpus"])
                self.assertTrue(all(0 <= a <= b <= 30 for a, b in meta["planned"][0]))

    def test_a_chunk_repeats_exactly_and_a_pass_draws_anew(self):
        chunk = next(c for c in self.chunks if c["corpus"] == "vctk")
        first = pm.render_chunk((chunk, pm.SEED, pm.MIN_ACTIVE_S))
        again = pm.render_chunk((chunk, pm.SEED, pm.MIN_ACTIVE_S))
        self.assertEqual(first, again)
        other = pm.render_chunk((dict(chunk, **{"pass": 1}), pm.SEED, pm.MIN_ACTIVE_S))
        self.assertNotEqual(first[0][0][1], other[0][0][1])

    def test_seconds_in_dropped_samples_are_counted_and_a_silent_record_is_not_rendered(self):
        chunk = next(c for c in self.chunks if c["corpus"] == "jsut")
        samples, stats = pm.render_chunk((chunk, pm.SEED, 31.0))  # no sample can hold 31 s of speech
        self.assertEqual((samples, stats["samples"]), ([], 0))
        self.assertAlmostEqual(stats["dropped_placed_seconds"], stats["placed_seconds"], places=3)
        with mock.patch.object(units, "render_track", lambda plan, side: np.zeros(pm.WINDOW_S * SR, np.float32)):
            samples, stats = pm.render_chunk((chunk, pm.SEED, pm.MIN_ACTIVE_S))
        self.assertEqual((samples, stats["records"] >= 1), ([], True))


class StageTests(Fixture):
    """produce, verify and pack over the synthetic indexes, with two passes, two tars per source and no minimum."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.parts, cls.out, cls.report = cls.work / "parts", cls.work / "shards", cls.work / "verify.json"
        cls.patches = [mock.patch.object(degrade, "degrade_24k", stub_chain),
                       mock.patch.object(pm, "PASSES", {s: 2 for s in SOURCES}),
                       mock.patch.object(pm, "MIN_SAMPLES", {s: 2 for s in SOURCES}),
                       # A few seconds per speaker: one sample dropped for too little speech is a large share.
                       mock.patch.object(pm, "LIMITS", {"utterances_without_unit": 1.0, "dropped_placed_seconds": 1.0}),
                       mock.patch.object(pm, "BLOCK", 2), mock.patch.object(pm, "SLOTS", 2),
                       mock.patch.object(pm, "TAR_SAMPLES", 2), mock.patch.object(pm, "MAX_TARS", 4)]
        for patch in cls.patches:
            patch.start()
        common = ["--libritts-index", str(cls.libritts_index), "--corpora-index", str(cls.corpora_index),
                  "--parts", str(cls.parts)]
        for task in range(2):
            pm.main(["produce", *common, "--noise", str(cls.work / "noise"), "--task", str(task), "--tasks", "2",
                     "--processes", "2"])
        cls.common = common

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()

    def part_keys(self) -> set[str]:
        return {key for tar in self.parts.glob("*/*.tar") for key in read_tar(tar)}

    def test_1_verify_accepts_the_parts_and_finds_each_fault(self):
        pm.main(["verify", *self.common, "--report", str(self.report)])
        report = json.loads(self.report.read_text())
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["libritts_rows_not_usable"], 1)
        self.assertEqual(report["sources"]["libritts"]["utterances"], 2 * 5)
        self.assertEqual(report["sources"]["expresso"]["index_utterances"], 2 + 2)  # read rows and two channels
        self.assertEqual(sum(s["samples"] for s in report["sources"].values()), len(self.part_keys()))
        mark = sorted((self.parts / "vctk").glob("*.json"))[0]
        hidden = mark.with_suffix(".hidden")
        mark.rename(hidden)
        with self.assertRaises(SystemExit):
            pm.main(["verify", *self.common, "--report", str(self.report)])
        problems = json.loads(self.report.read_text())["problems"]
        self.assertTrue(any("is not done" in p for p in problems) and any("vctk:" in p for p in problems))
        hidden.rename(mark)
        with mock.patch.object(pm, "MIN_SAMPLES", {s: 1000 for s in SOURCES}), self.assertRaises(SystemExit):
            pm.main(["verify", *self.common, "--report", str(self.report)])
        with mock.patch.object(pm, "SEED", 1), self.assertRaisesRegex(SystemExit, "other settings"):
            pm.main(["verify", *self.common, "--report", str(self.report)])

    def test_2_pack_gives_every_sample_once_in_equal_tars_a_loader_can_read(self):
        pm.main(["pack", *self.common, "--out", str(self.out), "--processes", "2"])
        packed = {}
        for source in SOURCES:
            summary = json.loads((self.out / source / "_packed.json").read_text())
            tars = sorted((self.out / source).glob("*.tar"))
            self.assertEqual([p.name for p in tars], [f"mf-{source}-{k:05d}.tar" for k in range(summary["tars"])])
            self.assertEqual(summary["tars"] % 2, 0)
            sizes = [len(read_tar(p)) for p in tars]
            self.assertEqual([min(sizes), max(sizes)], summary["samples_per_tar"])
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            self.assertFalse(list((self.out / source).glob("*.partial*")))
            manifest = (self.out / source / "manifest.tsv").read_text().splitlines()
            self.assertEqual(manifest[0].split("\t"), ["sample", "tar", "speaker", "seconds"])
            order = []
            for path in tars:
                for key, sample in pm.read_samples(path):
                    self.assertEqual(set(sample), set(units.MEMBERS))
                    record = decode_record(sample)
                    self.assertEqual(tuple(record["input_wav"].shape), (4, 30 * SR))
                    self.assertEqual(pm.SOURCES[record["meta"]["speakers"][0].split(":")[0]], source)
                    packed[key] = sample
                    order.append((key, path.name))
            self.assertEqual([tuple(line.split("\t")[:2]) for line in manifest[1:]], order)
            self.assertEqual(summary["samples"], len(order))
        self.assertEqual(set(packed), self.part_keys())
        parts = {key: sample for tar in self.parts.glob("*/*.tar") for key, sample in read_tar(tar).items()}
        self.assertEqual(packed, parts)
        before = (self.out / "jsut" / "_packed.json").read_text()
        pm.main(["pack", *self.common, "--out", str(self.out), "--processes", "2"])  # accepted as it is
        self.assertEqual((self.out / "jsut" / "_packed.json").read_text(), before)
        sorted((self.out / "jsut").glob("*.tar"))[0].unlink()
        names = [name for source, name, _ in pm.all_blocks(SimpleNamespace(
            libritts_index=self.libritts_index, corpora_index=self.corpora_index)) if source == "jsut"]
        with self.assertRaisesRegex(RuntimeError, "clear it"):
            pm.pack_source(self.parts, self.out, "jsut", names)

    def test_tar_counts_are_multiples_of_the_slots(self):
        self.assertEqual([pm.tar_count(n) for n in (2, 5, 9, 100)], [2, 2, 4, 4])
        with self.assertRaises(ValueError):
            pm.tar_count(1)


class UtteranceTests(Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rng = np.random.default_rng(11)
        cls.fleurs = cls.work / "fleurs_r"
        write_tar(cls.fleurs / "data-00000.tar.gz", {
            "th_th/train/train/111.wav.audio.wav": audio_bytes(speech(rng, 6.0, 16000), 16000),
            "th_th/train/train/112.wav.audio.wav": audio_bytes(speech(rng, 0.4, SR), SR),  # too little speech
            "ja_jp/train/train/113.wav.audio.wav": audio_bytes(speech(rng, 34.0, SR), SR),  # cut at 30 s
            "ja_jp/train/train/113.txt": b"not audio"})
        write_tar(cls.fleurs / "data-00001.tar.gz", {
            "sw_ke/train/train/211.wav.audio.wav": audio_bytes(speech(rng, 5.0, SR), SR)})
        cls.out = cls.work / "fleursr"
        with mock.patch.object(degrade, "degrade_24k", stub_chain):
            for task in range(2):
                pu.main(["--fleurs", str(cls.fleurs), "--noise", str(cls.work / "noise"), "--out", str(cls.out),
                         "--task", str(task), "--tasks", "2", "--processes", "1"])

    def test_one_tar_per_shard_with_one_utterance_per_sample(self):
        counts = json.loads((self.out / "data-00000.json").read_text())
        self.assertEqual({k: counts[k] for k in ("seen", "written", "too_little_speech", "cut_at_30_s")},
                         {"seen": 3, "written": 2, "too_little_speech": 1, "cut_at_30_s": 1})
        samples = read_tar(self.out / "data-00000.tar")
        self.assertEqual(sorted(samples), ["fr-data-00000-0000", "fr-data-00000-0001"])
        manifest = (self.out / "data-00000.tsv").read_text().splitlines()
        self.assertEqual([line.split("\t")[2] for line in manifest[1:]], ["th_th", "ja_jp"])
        for key, sample in samples.items():
            record = decode_record(sample)
            meta = record["meta"]
            self.assertEqual(tuple(record["input_wav"].shape), (4, 30 * SR))
            self.assertEqual(record["active"].tolist(), [True, False, False, False])
            self.assertEqual((meta["n"], meta["timing"], meta["piece"]), (1, "single-utterance", 0))
            (start, stop), = meta["planned"][0]
            self.assertTrue(0 <= start < stop <= 30)
            target = record["input_wav"][0]  # the span is rounded to 1 ms, so leave 2 ms on either side
            self.assertFalse(target[: max(0, int(start * SR) - 48)].any() or target[int(stop * SR) + 48:].any())
        first = json.loads(samples["fr-data-00000-0000"]["meta.json"])
        self.assertEqual(first["speakers"], ["fleursr:th_th:111"])
        self.assertAlmostEqual(first["planned"][0][0][1] - first["planned"][0][0][0], 6.0, places=2)  # from 16 kHz
        self.assertTrue((self.out / "_done_00of02.json").exists() and (self.out / "_done_01of02.json").exists())

    def test_the_check_accepts_the_production_and_finds_faults(self):
        names = ["data-00000", "data-00001"]
        totals, problems = pu.check_shards(names, self.out)
        self.assertEqual((problems, totals["seen"], totals["written"]), ([], 4, 3))
        self.assertEqual(pu.main(["--fleurs", str(self.fleurs), "--out", str(self.out), "--check"]), 0)
        _, problems = pu.check_shards(names + ["data-00002"], self.out)
        self.assertEqual(problems, ["data-00002: no .tar, .tsv, .json"])
        _, problems = pu.check_shards(names[:1], self.out)
        self.assertEqual(problems, ["data-00001.tar belongs to no input shard"])
        _, problems = pu.check_shards(names, self.out, seed=1)
        self.assertEqual(len(problems), 2)
        self.assertEqual(pu.tar_problems(self.out / "data-00001.tar", 2), ["data-00001.tar: 1 samples, 2 written"])
        short = self.work / "short.tar"
        with tarfile.open(short, "w") as tar:
            units.add_member(tar, "fr-x-0000.targets.flac", b"0")
        self.assertEqual(pu.tar_problems(short, 1), ["short.tar: fr-x-0000 has ['targets.flac']"])

    def test_a_rerun_skips_a_finished_shard_and_stops_at_other_settings(self):
        shard = self.fleurs / "data-00001.tar.gz"
        before = (self.out / "data-00001.tar").read_bytes()
        with mock.patch.object(degrade, "degrade_24k", stub_chain):
            self.assertEqual(pu.one_shard((shard, self.out, pu.SEED, pu.MIN_ACTIVE_S, [])), ("data-00001", -1, 0))
            with self.assertRaisesRegex(RuntimeError, "new folder"):
                pu.one_shard((shard, self.out, pu.SEED + 1, pu.MIN_ACTIVE_S, []))
            fresh = self.work / "fleursr_again"
            fresh.mkdir()
            self.assertEqual(pu.one_shard((shard, fresh, pu.SEED, pu.MIN_ACTIVE_S, [])), ("data-00001", 1, 1))
        self.assertEqual((fresh / "data-00001.tar").read_bytes(), before)
        self.assertEqual(pu.task_shards(list(range(7)), 0, 2) + pu.task_shards(list(range(7)), 1, 2),
                         [0, 2, 4, 6, 1, 3, 5])


# ---- the degradation chain -------------------------------------------------------------------------------------

class NoiseAndClipTests(Fixture):
    def test_noise_files_come_in_a_seeded_order_with_one_channel(self):
        shards = degrade.noise_shards(self.work / "noise")
        self.assertEqual([p.name for p in shards], ["noise-00000.tar.gz"])
        a, b, *others = ([next(stream)["audio.flac"] for _ in range(6)]
                         for stream in (degrade.noise_samples(shards, seed) for seed in (3, 3, 4, 5, 6)))
        self.assertTrue(all(x[1] == SR and tuple(x[0].shape) == (1, SR) for x in a))
        self.assertTrue(all(torch.equal(x[0], y[0]) for x, y in zip(a, b)))
        self.assertFalse(all(torch.equal(x[0], y[0]) for c in others for x, y in zip(a, c)))
        with self.assertRaises(SystemExit):
            degrade.noise_shards(self.work / "libritts_index")

    def test_clipping_keeps_the_speech_of_a_sparse_track(self):
        rng = np.random.default_rng(2)
        track = torch.zeros(60 * SR)
        track[10 * SR: 11 * SR] = torch.from_numpy(0.3 * rng.standard_normal(SR).astype(np.float32))
        for seed in range(10):
            random.seed(seed)
            clipped = degrade.clip_speech({"noisy": (track.view(1, -1), SR)}, "noisy", "noisy")["noisy"][0].reshape(-1)
            kept = float((clipped ** 2).sum() / (track ** 2).sum())
            self.assertTrue(0.3 < kept <= 1.0 + 1e-6, (seed, kept))
            self.assertFalse(clipped[: 10 * SR].any())


_MP3: dict = {}


def mp3_error() -> str | None:
    """Why torchaudio cannot encode mp3 here, or None when it can; tried once."""
    if "error" not in _MP3:
        try:
            noise = 0.1 * torch.randn(4800, 1, generator=torch.Generator().manual_seed(0))
            degrade.codec_effectors()[0].apply(noise, units.SOURCE_SR)
            _MP3["error"] = None
        except Exception as error:  # torchaudio without its FFmpeg extension, or FFmpeg without an mp3 encoder
            _MP3["error"] = f"{type(error).__name__}: {error}"
    return _MP3["error"]


@unittest.skipIf(CHAIN is not None, f"the producer's degradations cannot be loaded: {CHAIN}")
class ChainTests(Fixture):
    def track(self, seconds: float = 12.0) -> np.ndarray:
        return speech(np.random.default_rng(4), seconds)

    def only(self, *stages: str):
        """Every one of these stages is applied, and no other."""
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(degrade, "PROBABILITY", 1.0))
        stack.enter_context(mock.patch.object(degrade, "STAGES", stages))
        return stack

    def need_mp3(self) -> None:
        error = mp3_error()
        if error is not None:
            self.skipTest(f"torchaudio cannot encode mp3: {error}")

    def test_the_mp3_step_encodes(self):
        self.need_mp3()
        track = torch.from_numpy(self.track())
        with self.only("codec"):
            clean, noisy, applied = degrade.degrade_track(track, units.SOURCE_SR, iter(()), 4)
        self.assertEqual(applied, ["codec"])
        self.assertEqual(noisy.shape, clean.shape)
        self.assertTrue(torch.isfinite(noisy).all())
        self.assertFalse(torch.equal(clean, noisy))
        # Still the same track: the level of the coded signal follows the clean one's over 50 ms frames.
        frames = [x[: x.numel() // 2400 * 2400].reshape(-1, 2400).square().mean(1).sqrt() for x in (clean, noisy)]
        self.assertGreater(float(torch.corrcoef(torch.stack(frames))[0, 1]), 0.5)

    def test_a_failing_encoder_stops_the_run(self):
        track = torch.from_numpy(self.track())
        with self.only("codec"), \
                mock.patch.object(degrade, "codec_effectors", lambda: [None for _ in degrade.QSCALES]), \
                self.assertRaisesRegex(RuntimeError, "mp3 encoder failed"):
            degrade.degrade_track(track, units.SOURCE_SR, iter(()), 4)

    def test_a_track_is_degraded_the_same_way_for_the_same_seed(self):
        self.need_mp3()
        shards = degrade.noise_shards(self.work / "noise")
        track = self.track()
        with mock.patch.object(degrade, "PROBABILITY", 1.0):
            a = degrade.degrade_24k(track, 5, shards)
            b = degrade.degrade_24k(track, 5, shards)
        self.assertEqual(a[2], list(degrade.STAGES))
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        self.assertEqual((a[0].shape, a[1].shape), (track.shape, track.shape))
        self.assertTrue(np.isfinite(a[1]).all() and not np.array_equal(a[0], a[1]))
        self.assertAlmostEqual(float(np.abs(a[0]).max()), 0.9, delta=1e-3)
        self.assertAlmostEqual(float(np.abs(a[1]).max()), 0.9, delta=1e-3)

    def test_without_a_stage_the_target_is_the_degraded_track(self):
        track = torch.from_numpy(self.track())
        with mock.patch.object(degrade, "PROBABILITY", 0.0):
            clean, noisy, applied = degrade.degrade_track(track, units.SOURCE_SR, iter(()), 1)
        self.assertEqual(applied, [])
        self.assertTrue(torch.equal(clean, noisy) and clean.shape == track.shape)
        self.assertAlmostEqual(float(clean.abs().max()), 0.9, delta=1e-3)

    def test_packet_loss_leaves_the_clean_target_whole(self):
        track = torch.from_numpy(self.track())
        with mock.patch.object(degrade, "PROBABILITY", 1.0), mock.patch.object(degrade, "STAGES", ("packet_loss",)):
            clean, noisy, applied = degrade.degrade_track(track, units.SOURCE_SR, iter(()), 4)
        self.assertEqual(applied, ["packet_loss"])
        zeroed = (noisy == 0) & (clean != 0)
        self.assertTrue(zeroed.any())
        self.assertTrue(torch.equal(clean[~zeroed], noisy[~zeroed]))

    def test_the_stages_are_drawn_per_track_from_the_seed(self):
        self.need_mp3()
        shards = degrade.noise_shards(self.work / "noise")
        track = self.track(6.0)
        chains = [tuple(degrade.degrade_24k(track, seed, shards)[2]) for seed in range(6)]
        self.assertEqual(chains, [tuple(degrade.degrade_24k(track, seed, shards)[2]) for seed in range(6)])
        self.assertGreater(len(set(chains)), 1)
        self.assertTrue(all(set(chain) <= set(degrade.STAGES) for chain in chains))


if __name__ == "__main__":
    unittest.main()
