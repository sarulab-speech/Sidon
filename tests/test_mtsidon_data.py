"""MT-Sidon's training data on tiny synthetic shards: segments with tracks, stacking for every speaker count, the
mixture's weights and peak rule, the present and active flags, the single-speaker sources, collation, the seeded
training order and the fixed validation order."""

import io
import itertools
import json
import random
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import torch

from sidon.dialoguesidon2.data import expand_urls, sample_seed
from sidon.mtsidon import data
from sidon.mtsidon.data import (MixtureDataModule, collate_mixtures, mix_sources, parse_sources, parse_stack,
                                rendered_stream, speech_seconds, split_records, stack_records, stack_segments,
                                turn_envelopes)

RATE = 24000
RELEASED_STACK = {"slots": 4, "counts": [1, 4], "min_active_s": 1.0, "turn_taking": 0.5, "min_block_s": 3.0,
                  "boundary_overlap_s": 1.0}
# The shards below give segments of under a second: shorter thresholds than the released ones.
TINY_STACK = {**RELEASED_STACK, "min_active_s": 0.5, "min_block_s": 0.2, "boundary_overlap_s": 0.1}
CORPUS_WEIGHTS = (6, 3, 1)


def write_conversation_shards(root: Path, shards: int = 4, records: int = 3, seed: int = 0) -> None:
    """train (shards) and valid (one shard): records of a little over 4 s with clean and degraded tracks [2, N]."""
    import webdataset as wds

    generator = torch.Generator().manual_seed(seed)
    for split, count in (("train", shards), ("valid", 1)):
        (root / split).mkdir(parents=True, exist_ok=True)
        for s in range(count):
            with wds.TarWriter(str(root / split / f"shard-{s:04d}.tar")) as sink:
                for r in range(records):
                    n = 4 * RATE + 480 * int(torch.randint(1, 20, (), generator=generator))
                    wav = 0.2 * torch.randn(2, n, generator=generator)
                    noisy = wav + 0.05 * torch.randn(2, n, generator=generator)
                    # noisy_mixture.pth is a member the loader does not read.
                    sink.write({"__key__": f"{split}-{s}-{r}", "input_wav.pth": wav, "noisy_input_wav.pth": noisy,
                                "noisy_mixture.pth": noisy.sum(0), "input_wav_lens.pth": torch.tensor([n]),
                                "sr.index": 24000})


def flac(audio: torch.Tensor) -> bytes:
    import soundfile

    stream = io.BytesIO()
    soundfile.write(stream, audio.numpy(), RATE, format="FLAC", subtype="PCM_16")
    return stream.getvalue()


def write_single_shards(root: Path, name: str, shards: int = 2, records: int = 3, seed: int = 0) -> None:
    """Pre-rendered single-speaker samples of about half a second; every second one is marked inactive."""
    import webdataset as wds

    generator = torch.Generator().manual_seed(seed)
    root.mkdir(parents=True, exist_ok=True)
    for s in range(shards):
        with wds.TarWriter(str(root / f"{name}-{s:04d}.tar")) as sink:
            for r in range(records):
                n = RATE // 2 + 100 * r + 7  # not a whole number of frames
                clean = 0.2 * torch.randn(n, generator=generator)
                degraded = clean + 0.05 * torch.randn(n, generator=generator)
                meta = {"n": 1, "active": [r % 2 == 0]}
                sink.write({"__key__": f"{name}-{s}-{r}", "targets.flac": flac(clean), "mixture.flac": flac(degraded),
                            "meta.json": json.dumps(meta).encode()})


def make_segments(count: int, length: int = RATE, seed: int = 0) -> list[dict]:
    """One segment per record, each 480 samples longer than the one before."""
    generator = torch.Generator().manual_seed(seed)
    items = []
    for i in range(count):
        n = length + 480 * i
        clean = 0.05 * torch.randn(2, n, generator=generator)
        noisy = clean + 0.01 * torch.randn(2, n, generator=generator)
        items.append({"__key__": f"rec{i}/0/0", "sr.index": 24000, "input_wav.pth": clean,
                      "noisy_input_wav.pth": noisy, "input_wav_lens.pth": torch.tensor([n])})
    return items


def replay_weights(generator: torch.Generator) -> torch.Tensor:
    """The two draws of one stacked record, in the data module's order: the mixing ratio, then the gain."""
    r = 0.3 + 0.4 * float(torch.rand((), generator=generator))
    gain = 10 ** ((2 * float(torch.rand((), generator=generator)) - 1) * 5.0 / 20)
    return torch.tensor([r, 1 - r]) * gain


def fingerprint(batch: dict) -> tuple:
    return (tuple(batch["names"]), tuple(batch["input_wav_lens"].tolist()), float(batch["input_wav"].double().sum()),
            float(batch["noisy_mixture"].double().sum()), batch["present"].tolist(), batch["active"].tolist())


def read(loader, count: int) -> list[dict]:
    """The first batches of a loader, with the single-speaker streams of this process started afresh."""
    data._SOURCE_STREAMS.clear()
    data._CHOICE_RNGS.clear()
    return list(itertools.islice(loader, count))


def kind(name: str) -> str:
    return "corpus" if name.startswith("corpus") else "fleurs" if name.startswith("fleurs") else "stacked"


class StackingTests(unittest.TestCase):
    def test_split_keeps_both_kinds_of_track(self):
        n = 4 * RATE
        generator = torch.Generator().manual_seed(0)
        wav, noisy = torch.randn(2, n, generator=generator), torch.randn(2, n, generator=generator)
        record = {"__key__": "r", "sr.index": 24000, "input_wav.pth": wav, "noisy_input_wav.pth": noisy,
                  "input_wav_lens.pth": torch.tensor([n])}
        segments = list(split_records([record], seconds=1.0))
        self.assertEqual([s["__key__"] for s in segments], ["r/0/0", "r/0/24000", "r/0/48000", "r/0/72000"])
        for k, segment in enumerate(segments):
            self.assertEqual(int(segment["input_wav_lens.pth"]), RATE)
            self.assertTrue(torch.equal(segment["input_wav.pth"], wav[:, k * RATE:(k + 1) * RATE]))
            self.assertTrue(torch.equal(segment["noisy_input_wav.pth"], noisy[:, k * RATE:(k + 1) * RATE]))
        self.assertEqual(len(list(split_records([record], seconds=30))), 1)
        del record["noisy_input_wav.pth"]
        with self.assertRaises(ValueError):
            list(split_records([record], seconds=1.0))

    def test_mixture_weights_gains_and_peak_rule(self):
        generator = torch.Generator().manual_seed(3)
        clean = [0.01 * torch.randn(2, 4800, generator=generator) for _ in range(2)]
        noisy = [0.01 * torch.randn(2, 4800, generator=generator) for _ in range(2)]
        keep = [torch.tensor([True, True]), torch.tensor([False, True])]
        mixture, targets, info = stack_records(clean, noisy, keep, torch.Generator().manual_seed(11))
        replay = torch.Generator().manual_seed(11)
        expected = torch.zeros(4800)
        for k in range(2):
            w = replay_weights(replay)
            ratio, gain = float(w[0] / w.sum()), float(w.sum())
            self.assertTrue(0.3 <= ratio <= 0.7 and 10 ** -0.25 <= gain <= 10 ** 0.25)
            self.assertEqual(info["weights"][k], w.tolist())
            for s in range(2):
                if keep[k][s]:
                    expected = expected + w[s] * noisy[k][s]
        self.assertEqual(info["scale"], 1.0)
        self.assertTrue(torch.allclose(mixture, expected, atol=1e-7))
        # The clean targets are neither weighted nor scaled; a dropped speaker has no row.
        kept = torch.stack([clean[0][0], clean[0][1], clean[1][1]])
        self.assertTrue(torch.equal(targets, kept))
        loud = [400 * track for track in noisy]
        mixture, targets, info = stack_records(clean, loud, keep, torch.Generator().manual_seed(11))
        self.assertLess(info["scale"], 1.0)
        self.assertAlmostEqual(float(mixture.abs().max()), 0.99, places=5)
        self.assertTrue(torch.allclose(mixture, 400 * expected * info["scale"], atol=1e-5))
        self.assertTrue(torch.equal(targets, kept))

    def test_every_speaker_count_takes_its_segments_and_draws(self):
        for n in (1, 2, 3, 4):
            for turn_taking in (0.0, 0.5):
                if turn_taking and n > 2:
                    continue  # a mixture of two segments draws for turn-taking: test_turn_taking
                items = make_segments(6)
                # With one segment per mixture no turn-taking draw is made, whatever its probability.
                options = {**RELEASED_STACK, "counts": [n, n], "turn_taking": turn_taking}
                out = list(stack_segments(items, seed=5, **options))
                need = (n + 1) // 2
                self.assertEqual(len(out), 6 // need)
                replay = torch.Generator().manual_seed(5)
                for index, record in enumerate(out):
                    chosen = items[index * need:(index + 1) * need]
                    self.assertEqual(record["__key__"], "+".join(item["__key__"] for item in chosen))
                    length = min(int(item["input_wav_lens.pth"]) for item in chosen)
                    torch.randint(n, n + 1, (), generator=replay)  # the speaker count
                    keep = [[True, True] for _ in chosen]
                    if n % 2:
                        keep[-1][int(torch.randint(2, (), generator=replay))] = False  # the dropped speaker
                    expected, rows = torch.zeros(length), []
                    for item, kept in zip(chosen, keep):
                        w = replay_weights(replay)
                        for s in range(2):
                            if kept[s]:
                                expected = expected + w[s] * item["noisy_input_wav.pth"][s, :length]
                                rows.append(item["input_wav.pth"][s, :length])
                    self.assertEqual(len(rows), n)
                    self.assertLess(float(expected.abs().max()), 0.99)
                    self.assertEqual(tuple(record["input_wav.pth"].shape), (4, length))
                    self.assertEqual(int(record["input_wav_lens.pth"]), length)
                    self.assertTrue(torch.equal(record["input_wav.pth"][:n], torch.stack(rows)))
                    self.assertEqual(float(record["input_wav.pth"][n:].abs().sum()), 0.0)
                    self.assertTrue(torch.allclose(record["noisy_mixture.pth"], expected, atol=1e-7))
                    self.assertEqual(record["present.pth"].tolist(), [k < n for k in range(4)])
                    self.assertEqual(record["active.pth"].tolist(), [k < n for k in range(4)])

    def test_counts_are_drawn_from_the_whole_range(self):
        out = list(stack_segments(make_segments(60), seed=1, **{**RELEASED_STACK, "turn_taking": 0.0}))
        counts = [int(record["present.pth"].sum()) for record in out]
        self.assertEqual(set(counts), {1, 2, 3, 4})
        replay = torch.Generator().manual_seed(1)
        first = int(torch.randint(1, 5, (), generator=replay))
        self.assertEqual(counts[0], first)

    def test_a_mixture_takes_segments_of_different_records(self):
        items = make_segments(3)
        items[1]["__key__"] = "rec0/0/24000"
        out = list(stack_segments(items, seed=0, **{**RELEASED_STACK, "counts": [4, 4]}))
        self.assertEqual([record["__key__"] for record in out], ["rec0/0/0+rec2/0/0"])

    def test_turn_taking_gates_clean_and_degraded_tracks(self):
        items = make_segments(2, length=2 * RATE)
        options = {**TINY_STACK, "counts": [4, 4], "turn_taking": 1.0, "min_active_s": 1.0}
        (record,) = stack_segments(items, seed=9, **options)
        length = 2 * RATE
        replay = torch.Generator().manual_seed(9)
        torch.randint(4, 5, (), generator=replay)  # the speaker count
        torch.rand((), generator=replay)  # turn-taking or parallel
        envelope = turn_envelopes(2, length, replay, options["min_block_s"], options["boundary_overlap_s"])
        self.assertEqual(tuple(envelope.shape), (2, length))
        self.assertTrue(0.0 <= float(envelope.min()) and float(envelope.max()) <= 1.0)
        self.assertEqual(envelope.amax(1).tolist(), [1.0, 1.0])  # every conversation owns a block
        self.assertTrue(bool((envelope == 0).any(1).all()))  # and is silent in another's
        clean = [item["input_wav.pth"][:, :length] * gate for item, gate in zip(items, envelope)]
        noisy = [item["noisy_input_wav.pth"][:, :length] * gate for item, gate in zip(items, envelope)]
        mixture, targets, _ = stack_records(clean, noisy, None, replay)
        self.assertTrue(torch.equal(record["input_wav.pth"], targets))
        self.assertTrue(torch.equal(record["noisy_mixture.pth"], mixture))
        self.assertEqual(record["present.pth"].tolist(), [True] * 4)

    def test_active_needs_a_second_of_speech(self):
        n = 2 * RATE
        generator = torch.Generator().manual_seed(2)
        clean = torch.zeros(2, n)
        clean[0] = 0.05 * torch.randn(n, generator=generator)
        clean[1, :RATE // 2] = 0.05 * torch.randn(RATE // 2, generator=generator)
        self.assertEqual(speech_seconds(clean[0]), 2.0)
        self.assertEqual(speech_seconds(clean[1]), 0.5)
        self.assertEqual(speech_seconds(torch.zeros(n)), 0.0)
        item = {"__key__": "rec/0/0", "sr.index": 24000, "input_wav.pth": clean, "noisy_input_wav.pth": clean.clone(),
                "input_wav_lens.pth": torch.tensor([n])}
        (record,) = stack_segments([item], seed=0, **{**RELEASED_STACK, "counts": [2, 2]})
        self.assertEqual(record["present.pth"].tolist(), [True, True, False, False])
        self.assertEqual(record["active.pth"].tolist(), [True, False, False, False])

    def test_collate_pads_and_stacks_the_flags(self):
        records = [{"__key__": f"k{i}", "sr.index": 24000, "input_wav.pth": torch.ones(4, n),
                    "noisy_mixture.pth": torch.ones(n), "input_wav_lens.pth": torch.tensor([n]),
                    "present.pth": torch.tensor([True, i == 0, False, False]),
                    "active.pth": torch.tensor([True, False, False, False])} for i, n in enumerate((4800, 3360))]
        batch = collate_mixtures(records)
        self.assertEqual(tuple(batch["input_wav"].shape), (2, 4, 4800))
        self.assertEqual(tuple(batch["noisy_mixture"].shape), (2, 4800))
        self.assertEqual(batch["input_wav_lens"].tolist(), [4800, 3360])
        self.assertEqual(float(batch["input_wav"][1, :, 3360:].abs().sum()), 0.0)
        self.assertEqual(float(batch["noisy_mixture"][1, 3360:].abs().sum()), 0.0)
        self.assertEqual(batch["present"].tolist(), [[True, True, False, False], [True, False, False, False]])
        self.assertEqual(batch["active"].tolist(), [[True, False, False, False]] * 2)
        self.assertEqual(batch["present"].dtype, torch.bool)
        self.assertEqual((batch["sr"], batch["names"]), (24000, ["k0", "k1"]))
        records[0]["noisy_mixture.pth"][5] = float("nan")
        with self.assertRaises(ValueError):
            collate_mixtures(records)

    def test_source_shares_and_corpus_weights(self):
        sources = [{"choices": [{"urls": [f"corpus{k}"], "weight": float(w)} for k, w in enumerate(CORPUS_WEIGHTS)],
                    "fraction": 0.10}, {"urls": ["fleurs"], "fraction": 0.15}]

        def stream(name, urls, slots, seed):
            return itertools.repeat({"__key__": f"source-{name}:{urls[0]}"})

        data._CHOICE_RNGS.clear()
        stacked = ({"__key__": "stacked"} for _ in range(6000))
        with patch.object(data, "source_stream", side_effect=stream):
            names = [record["__key__"] for record in mix_sources(stacked, sources, 4, seed=123)]
        self.assertEqual(names.count("stacked"), 6000)  # the stream ends with the stacked records
        corpus = [name for name in names if name.startswith("source-0.")]
        self.assertAlmostEqual(len(corpus) / len(names), 0.10, delta=0.015)
        self.assertAlmostEqual(names.count("source-1:fleurs") / len(names), 0.15, delta=0.02)
        for k, weight in enumerate(CORPUS_WEIGHTS):
            self.assertAlmostEqual(corpus.count(f"source-0.{k}:corpus{k}") / len(corpus), weight / 10, delta=0.06)
        # One draw per sample decides the source, and a generator of the source and worker its corpus.
        draws, choices = random.Random(123), random.Random("123:choice:0:0")
        bounds = list(itertools.accumulate((0.10, 0.15)))
        for name in names:
            u = draws.random()
            if u < bounds[0]:
                k = choices.choices(range(3), weights=tuple(float(w) for w in CORPUS_WEIGHTS))[0]
                self.assertEqual(name, f"source-0.{k}:corpus{k}")
            else:
                self.assertEqual(name, "source-1:fleurs" if u < bounds[1] else "stacked")

    def test_options_are_checked(self):
        self.assertEqual(parse_stack(RELEASED_STACK), RELEASED_STACK)
        for wrong in ({**RELEASED_STACK, "counts": [1, 5]}, {**RELEASED_STACK, "counts": [0, 4]},
                      {**RELEASED_STACK, "turn_taking": 1.5}, {**RELEASED_STACK, "pool": 32},
                      {key: value for key, value in RELEASED_STACK.items() if key != "min_active_s"}):
            with self.assertRaises(ValueError):
                parse_stack(wrong)
        with tempfile.TemporaryDirectory() as directory:
            for wrong in ([{"fraction": 0.6, "urls": [directory]}, {"fraction": 0.6, "urls": [directory]}],
                          [{"fraction": 0.0, "urls": [directory]}],
                          [{"fraction": 0.1, "urls": [directory], "max_count": 4}],
                          [{"fraction": 0.1, "choices": [{"urls": [directory], "weight": 1}]}],
                          [{"fraction": 0.1, "urls": [str(Path(directory) / "missing")]}]):
                with self.assertRaises(ValueError):
                    parse_sources(wrong)
            self.assertEqual(parse_sources(None), [])


class DataModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.conversations, cls.single = root / "conversations", root / "single"
        write_conversation_shards(cls.conversations)
        for index, name in enumerate(("corpus0", "corpus1", "corpus2", "fleurs")):
            write_single_shards(cls.single / name, name, seed=index)

    @classmethod
    def tearDownClass(cls):
        data._SOURCE_STREAMS.clear()
        data._CHOICE_RNGS.clear()
        cls.directory.cleanup()

    def sources(self) -> list[dict]:
        return [{"fraction": 0.10, "choices": [{"urls": [str(self.single / f"corpus{k}")], "weight": weight}
                                               for k, weight in enumerate(CORPUS_WEIGHTS)]},
                {"fraction": 0.15, "urls": [str(self.single / "fleurs")]}]

    def module(self, seed: str = "a", workers: int = 0) -> MixtureDataModule:
        return MixtureDataModule([str(self.conversations / "train")], [str(self.conversations / "valid")],
                                 stack=TINY_STACK, data_seed=seed, single_speaker_sources=self.sources(),
                                 batch_size=2, num_workers=workers, segment_seconds=1.0)

    def test_single_speaker_samples_decode_as_mixtures(self):
        urls = expand_urls([str(self.single / "corpus0")])
        keys = sorted(f"corpus0-{s}-{r}" for s in range(2) for r in range(3))
        stream = rendered_stream(urls, 4, seed=1)
        first = list(itertools.islice(stream, 6))
        self.assertEqual(sorted(record["__key__"] for record in first), keys)
        # The stream goes on with another pass over the shards.
        self.assertEqual(sorted(record["__key__"] for record in itertools.islice(stream, 6)), keys)
        stream.close()
        for record in first:
            self.assertEqual(int(record["input_wav_lens.pth"]), 12000)  # whole 480-sample frames
            self.assertEqual(tuple(record["input_wav.pth"].shape), (4, 12000))
            self.assertEqual(tuple(record["noisy_mixture.pth"].shape), (12000,))
            self.assertGreater(float(record["input_wav.pth"][0].abs().sum()), 0.0)
            self.assertEqual(float(record["input_wav.pth"][1:].abs().sum()), 0.0)
            self.assertEqual(record["present.pth"].tolist(), [True, False, False, False])
            marked = int(record["__key__"].rsplit("-", 1)[1]) % 2 == 0
            self.assertEqual(record["active.pth"].tolist(), [marked, False, False, False])

    def test_training_order_follows_the_data_seed(self):
        first = read(self.module("a").train_dataloader(), 12)
        again = read(self.module("a").train_dataloader(), 12)
        other = read(self.module("b").train_dataloader(), 12)
        self.assertEqual([fingerprint(batch) for batch in first], [fingerprint(batch) for batch in again])
        self.assertNotEqual([fingerprint(batch) for batch in first], [fingerprint(batch) for batch in other])
        for batch in first:
            size = int(batch["input_wav_lens"].max())
            self.assertEqual(tuple(batch["input_wav"].shape), (2, 4, size))
            self.assertEqual(tuple(batch["noisy_mixture"].shape), (2, size))
            self.assertEqual(batch["sr"], 24000)
            self.assertTrue(bool(batch["present"][:, 0].all()))
            self.assertFalse(bool((batch["active"] & ~batch["present"]).any()))
            for row, length in enumerate(batch["input_wav_lens"].tolist()):
                self.assertEqual(length % 480, 0)
                self.assertEqual(float(batch["input_wav"][row, :, length:].abs().sum()), 0.0)
                self.assertEqual(float(batch["noisy_mixture"][row, length:].abs().sum()), 0.0)
                absent = ~batch["present"][row]
                self.assertEqual(float(batch["input_wav"][row, absent].abs().sum()), 0.0)
        # The source of every sample and the first stacked mixture's speaker count follow the "stack" seed.
        names = [name for batch in first for name in batch["names"]]
        seed = sample_seed(0, "stack", "a")
        draws = random.Random(seed)
        expected = []
        for _ in names:
            u = draws.random()
            expected.append("corpus" if u < 0.10 else "fleurs" if u < 0.10 + 0.15 else "stacked")
        self.assertEqual([kind(name) for name in names], expected)
        self.assertEqual(set(expected), {"corpus", "fleurs", "stacked"})
        count = int(torch.randint(1, 5, (), generator=torch.Generator().manual_seed(seed)))
        present = torch.cat([batch["present"] for batch in first])
        self.assertEqual(int(present[expected.index("stacked")].sum()), count)
        for name, row in zip(names, present.tolist()):
            if kind(name) == "stacked":
                segments = name.split("+")
                self.assertEqual(len(segments), (sum(row) + 1) // 2)
                self.assertEqual(len({segment.rsplit("/", 2)[0] for segment in segments}), len(segments))
                self.assertTrue(all(segment.startswith("train-") for segment in segments))
            else:
                self.assertEqual(row, [True, False, False, False])

    def test_validation_order_is_fixed_and_has_no_single_speaker_source(self):
        first = read(self.module("a").val_dataloader(), 3)
        again = read(self.module("b").val_dataloader(), 3)
        self.assertEqual([fingerprint(batch) for batch in first], [fingerprint(batch) for batch in again])
        names = [name for batch in first for name in batch["names"]]
        self.assertTrue(all(segment.startswith("valid-") for name in names for segment in name.split("+")))
        self.assertTrue(names[0].startswith("valid-0-0/0/0"))  # the stored order
        replay = torch.Generator().manual_seed(zlib.crc32(b"validation-stack"))
        self.assertEqual(int(first[0]["present"][0].sum()), int(torch.randint(1, 5, (), generator=replay)))

    def test_spawned_workers_repeat_the_order(self):
        def batches() -> list[tuple]:
            iterator = iter(self.module("a", workers=2).train_dataloader())
            result = [fingerprint(next(iterator)) for _ in range(4)]
            del iterator  # stops the workers
            return result

        first = batches()
        self.assertEqual(first, batches())
        self.assertEqual(len(first), 4)

    def test_every_rank_and_worker_needs_a_shard_of_every_source(self):
        with self.assertRaises(ValueError):
            self.module("a", workers=4).train_dataloader()  # two shards per source
        with self.assertRaises(ValueError):
            MixtureDataModule([str(self.conversations / "train")], [str(self.conversations / "valid")],
                              stack=TINY_STACK, data_seed="")

    def test_released_config_builds_the_data_module(self):
        import hydra
        from hydra import compose, initialize_config_dir

        choices = [f"data.datamodule.single_speaker_sources.0.choices.{k}.urls=['{self.single / f'corpus{k % 3}'}']"
                   for k in range(8)]
        overrides = [f"data.datamodule.train_urls=['{self.conversations / 'train'}']",
                     f"data.datamodule.val_urls=['{self.conversations / 'valid'}']",
                     f"data.datamodule.single_speaker_sources.1.urls=['{self.single / 'fleurs'}']", *choices]
        config = Path(__file__).resolve().parents[1] / "config"
        with initialize_config_dir(config_dir=str(config), version_base=None):
            cfg = compose("mtsidon", overrides=overrides)
        module = hydra.utils.instantiate(cfg.data.datamodule)
        self.assertIsInstance(module, MixtureDataModule)
        self.assertEqual(module.stack, RELEASED_STACK)
        self.assertIs(type(module.stack), dict)
        self.assertIs(type(module.stack["counts"]), list)
        self.assertEqual([source["fraction"] for source in module.sources], [0.10, 0.15])
        self.assertEqual([choice["weight"] for choice in module.sources[0]["choices"]],
                         [151948.0, 52998.0, 51991.0, 47975.0, 3412.0, 1924.0, 1812.0, 436.0])
        self.assertTrue(all(type(choice["urls"]) is list and len(choice["urls"]) == 2
                            for choice in module.sources[0]["choices"]))
        self.assertEqual(len(module.sources[1]["urls"]), 2)
        self.assertEqual((len(module.train_urls), len(module.val_urls)), (4, 1))
        self.assertEqual((module.batch_size, module.val_batch_size, module.num_workers, module.segment_seconds),
                         (8, 8, 8, 30))
        self.assertEqual((cfg.seed, cfg.train.trainer.max_steps, cfg.model.cfg.optim.max_steps), (42, 100000, 100000))
        self.assertEqual(cfg.model.lightning_module._target_, "sidon.model.mtsidon.lightning_module.MTSidon")
        # The training entry imports, and its callbacks and trainer options build from the config.
        from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

        import sidon.mtsidon.train as train

        self.assertTrue(callable(train.main) and callable(train.build_model))
        callbacks = [hydra.utils.instantiate(callback) for callback in cfg.train.callbacks]
        self.assertEqual([type(callback) for callback in callbacks],
                         [ModelCheckpoint, LearningRateMonitor, ModelCheckpoint])
        self.assertEqual((callbacks[0].monitor, callbacks[2].monitor), ("val/assignment", "step"))
        options = dict(hydra.utils.instantiate(cfg.train.trainer))
        self.assertEqual((options["devices"], options["num_nodes"], options["precision"], options["gradient_clip_val"]),
                         (8, 4, "bf16-mixed", None))


if __name__ == "__main__":
    unittest.main()
