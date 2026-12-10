"""Training data of MT-Sidon: degraded mixtures of one to four speakers with every speaker's clean track.

Conversation shards hold one two-speaker conversation per record (at most 120 s at 24 kHz):
  input_wav.pth        clean speakers, float32 [2, N] (or [1, 2, N])
  noisy_input_wav.pth  each speaker's degraded track, float32 with the shape of input_wav
  input_wav_lens.pth   valid length(s), [1]
  sr.index             24000
Single-speaker shards hold pre-rendered samples (other members of both kinds of shard are ignored):
  targets.flac         the clean speech, 24 kHz, one channel per speaker (one channel here)
  mixture.flac         its degraded version, 24 kHz mono
  meta.json            {"active": [bool per channel], ...}: the `active` flag of every channel

Training reads the conversation shards in a seeded order and cuts every record into segments of segment_seconds.
Stacking (stack_segments): a mixture has n ~ U{counts} speakers from ceil(n / 2) segments of different records, cut
to the shortest; for odd n the last segment keeps one speaker, drawn at random. With probability turn_taking the
segments of a mixture take turns (turn_envelopes: blocks of at least min_block_s, each conversation owning at least
one, neighbours overlapping by up to boundary_overlap_s), otherwise they run in parallel. Each segment's degraded
tracks are mixed with weights (r, 1 - r), r ~ U(0.3, 0.7), and a gain of U(-5, 5) dB; a mixture whose peak exceeds
0.99 is scaled down. The clean targets are not weighted. Sources (mix_sources): each output is then, by one draw, a
sample of a single-speaker source or the next stacked mixture; a source with choices takes one of them by weight.

Batches: input_wav [B, S, N] (the clean tracks, present speakers first, zero rows after; zero padded), present
[B, S] bool, active [B, S] bool (a stacked mixture: present, with at least stack.min_active_s seconds of speech; a
single-speaker sample: its meta.json), noisy_mixture [B, N], input_wav_lens [B], sr (24000) and names. Input
features are computed on the model device.

The training order (shards, records, segments, speaker counts, gains, sources) is a function of data_seed, the rank,
the worker and the start step. Validation stacks its shards in their stored order with a fixed seed and reads no
single-speaker source.

  python -m sidon.mtsidon.train 'data.datamodule.train_urls=[...]' 'data.datamodule.val_urls=[...]' ...
"""

import itertools
import math
import random
import zlib
from functools import partial

import torch
import webdataset as wds
from lightning import LightningDataModule
from torch import Tensor

from sidon.dialoguesidon2.data import every_shard, expand_urls, sample_seed, shard_seed
from sidon.model.dialoguesidon2.functional import finite_or_raise, length_mask

MEMBERS = {"__key__", "__url__", "input_wav.pth", "input_wav_lens.pth", "noisy_input_wav.pth", "sr.index"}
STACK_KEYS = ("slots", "counts", "min_active_s", "turn_taking", "min_block_s", "boundary_overlap_s")
# Each stacked conversation: the mixing range of its two tracks, its gain range (dB) and the mixture's peak limit.
MIX_RANGE = (0.3, 0.7)
RECORD_GAIN_DB = 5.0
PEAK = 0.99


def conversation_members(record: dict) -> dict:
    """The members the loader reads; others (stored mixtures, cached features) are dropped before decoding."""
    return {key: value for key, value in record.items() if key in MEMBERS}


def split_records(records, seconds: float):
    """Split each conversation into near-equal, frame-aligned segments of at most `seconds` (120 s: 4 segments of
    30 s), each with its clean tracks (input_wav.pth [2, n]) and degraded tracks (noisy_input_wav.pth [2, n])."""
    limit = max(1, round(seconds * 50))
    for record in records:
        if int(record["sr.index"]) != 24000:
            raise ValueError("MT-Sidon requires 24 kHz waveforms")
        wav = record["input_wav.pth"]
        if wav.ndim == 2:
            wav = wav[None]
        lens = record.get("input_wav_lens.pth", torch.full((wav.size(0),), wav.size(-1)))
        lens = torch.as_tensor(lens).reshape(-1).long()
        length_mask(lens, wav.size(-1))
        if (lens > 120 * 24000).any():
            raise ValueError("Conversation exceeds 120 seconds; prepare bounded records")
        key = str(record.get("__key__", "unknown"))
        if "noisy_input_wav.pth" not in record:
            raise ValueError(f"{key} has no noisy_input_wav.pth; stacking needs the per-speaker degraded tracks")
        noisy = record["noisy_input_wav.pth"]
        if noisy.ndim == 2:
            noisy = noisy[None]
        if noisy.dtype != torch.float32 or noisy.shape != wav.shape:
            raise ValueError(f"noisy_input_wav must be float32 {list(wav.shape)} like input_wav, "
                             f"not {noisy.dtype} {list(noisy.shape)}")
        for i, length in enumerate(lens.tolist()):
            frames = -(-length // 480)
            count = -(-frames // limit)
            bounds = [min(k * frames // count * 480, length) for k in range(count + 1)]
            for start, end in zip(bounds, bounds[1:]):
                # Copies release the complete record while segments wait in the shuffle buffer.
                yield {"__key__": f"{key}/{i}/{start}", "sr.index": 24000,
                       "input_wav.pth": wav[i, :, start:end].clone(),
                       "input_wav_lens.pth": torch.tensor([end - start]),
                       "noisy_input_wav.pth": noisy[i, :, start:end].clone()}


def speech_seconds(track: Tensor, rate: int = 24000) -> float:
    """Seconds of speech in a clean track [N]: its 10-ms frames above max(p95 - 30 dB, -55 dBFS)."""
    hop = rate // 100
    frames = track[:track.numel() // hop * hop].float().reshape(-1, hop)
    if frames.numel() == 0:
        return 0.0
    level = 10 * torch.log10(frames.square().mean(1) + 1e-12)
    threshold = max(float(torch.quantile(level, 0.95)) - 30.0, -55.0)
    return float((level > threshold).sum()) / 100


def turn_envelopes(count: int, length: int, generator: torch.Generator, min_block_s: float = 3.0,
                   boundary_overlap_s: float = 1.0, rate: int = 24000, fade_s: float = 0.02) -> Tensor:
    """[count, length] gains in [0, 1] under which `count` conversations take turns in blocks of at least
    min_block_s, every conversation owning at least one block; block edges fade linearly over fade_s."""
    def uniform() -> float:
        return float(torch.rand((), generator=generator))

    total = length / rate
    # count <= blocks <= 3 count, as many as fit; equal blocks when no draw of the cuts fits in 20 tries.
    blocks = int(torch.randint(count, 3 * count + 1, (), generator=generator))
    blocks = max(count, min(blocks, int(total // min_block_s)))
    cuts = None
    for _ in range(20):
        points = sorted(uniform() * total for _ in range(blocks - 1))
        edges = [0.0, *points, total]
        if all(b - a >= min_block_s for a, b in zip(edges, edges[1:])):
            cuts = edges
            break
    if cuts is None:
        cuts = [total * j / blocks for j in range(blocks + 1)]
    owners = torch.randperm(count, generator=generator).tolist()
    owners += torch.randint(count, (blocks - count,), generator=generator).tolist()
    owners = [owners[i] for i in torch.randperm(blocks, generator=generator).tolist()]
    envelope = torch.zeros(count, length)
    fade = max(1, int(fade_s * rate))
    for j, owner in enumerate(owners):
        # Each block is widened by U(0, boundary_overlap_s / 2) on its inner sides: neighbours overlap briefly.
        start = cuts[j] - (uniform() * boundary_overlap_s / 2 if j > 0 else 0.0)
        end = cuts[j + 1] + (uniform() * boundary_overlap_s / 2 if j < blocks - 1 else 0.0)
        a, b = max(0, int(start * rate)), min(length, int(end * rate))
        window = torch.ones(b - a)
        if a > 0:
            window[:fade] = torch.linspace(0, 1, min(fade, b - a))[:window[:fade].numel()]
        if b < length:
            window[-fade:] = torch.minimum(window[-fade:], torch.linspace(1, 0, min(fade, b - a)))
        envelope[owner, a:b] = torch.maximum(envelope[owner, a:b], window)
    return envelope


def stack_records(clean: list[Tensor], noisy: list[Tensor], keep: list[Tensor] | None = None,
                  generator: torch.Generator | None = None) -> tuple[Tensor, Tensor, dict]:
    """Records' clean and degraded tracks (clean[k], noisy[k]: [2, N] float32) and kept speakers (keep[k]: [2] bool;
    None: both) -> (mixture [N], the kept speakers' clean targets [S, N] in record order, the draws as a dict)."""
    if not clean or len(clean) != len(noisy) or (keep is not None and len(keep) != len(clean)):
        raise ValueError("Expected matching lists of records")
    samples = clean[0].size(-1)
    mixture = torch.zeros(samples)
    targets, weights, gains = [], [], []
    for k, (c, n) in enumerate(zip(clean, noisy)):
        if c.shape != (2, samples) or n.shape != (2, samples):
            raise ValueError("Every record must be [2, N] on one timeline")
        kept = torch.ones(2, dtype=torch.bool) if keep is None else keep[k].bool()
        # The record's tracks get weights (r, 1 - r) and one gain. Both draws are made for every record, also when
        # one of its speakers is dropped. The clean targets are not weighted.
        r = MIX_RANGE[0] + (MIX_RANGE[1] - MIX_RANGE[0]) * float(torch.rand((), generator=generator))
        gain = 10 ** ((2 * float(torch.rand((), generator=generator)) - 1) * RECORD_GAIN_DB / 20)
        w = torch.tensor([r, 1 - r]) * gain
        for s in range(2):
            if kept[s]:
                mixture = mixture + w[s] * n[s]
                targets.append(c[s])
        weights.append(w.tolist())
        gains.append(gain)
    if not targets:
        raise ValueError("No speaker kept")
    # A mixture above the peak limit is scaled down as a whole.
    peak = float(mixture.abs().max())
    scale = PEAK / peak if peak > PEAK else 1.0
    return mixture * scale, torch.stack(targets), {"weights": weights, "gains": gains, "scale": scale}


def parse_stack(stack) -> dict:
    """data.datamodule.stack (the options of stack_segments; see the module docstring) as plain, checked values:
    slots, counts [lo, hi] with 1 <= lo <= hi <= slots, min_active_s, turn_taking, min_block_s, boundary_overlap_s."""
    stack = dict(stack)
    if set(stack) != set(STACK_KEYS):
        raise ValueError(f"stack takes {list(STACK_KEYS)}, not {sorted(stack)}")
    slots, counts = int(stack["slots"]), [int(count) for count in stack["counts"]]
    if len(counts) != 2 or not 1 <= counts[0] <= counts[1] <= slots:
        raise ValueError(f"stack needs 1 <= counts[0] <= counts[1] <= slots, not {counts} and {slots}")
    parsed = {"slots": slots, "counts": counts, **{key: float(stack[key]) for key in STACK_KEYS[2:]}}
    if not parsed["min_active_s"] > 0:
        raise ValueError("stack.min_active_s must be positive")
    if not 0.0 <= parsed["turn_taking"] <= 1.0:
        raise ValueError("stack.turn_taking is a probability")
    if not parsed["min_block_s"] > 0 or not parsed["boundary_overlap_s"] >= 0:
        raise ValueError("stack.min_block_s must be positive and boundary_overlap_s non-negative")
    return parsed


def record_of(key: str) -> str:
    """The source record of a segment key (split_records names segments <record>/<row>/<start>)."""
    return key.rsplit("/", 2)[0]


def stack_segments(segments, slots: int, counts: list[int], seed: int, min_active_s: float, turn_taking: float,
                   min_block_s: float, boundary_overlap_s: float, pool: int = 32):
    """Segments (split_records) -> mixtures of n ~ U{counts} speakers: input_wav.pth [slots, N] (present speakers
    first), present.pth and active.pth [slots] bool, noisy_mixture.pth [N], input_wav_lens.pth [1]."""
    # Every draw comes from this generator, in a fixed order: the count, the dropped speaker of an odd count, the
    # turn-taking draw and envelopes of a mixture of two segments, then each segment's ratio and gain.
    rng = torch.Generator().manual_seed(seed)
    # Segments wait here until a mixture can take them; the oldest leaves when more than `pool` wait, and segments
    # left at the end of the stream are dropped.
    waiting: list[dict] = []

    def draw_count() -> int:
        return int(torch.randint(counts[0], counts[1] + 1, (), generator=rng))

    n = draw_count()
    for segment in segments:
        waiting.append(segment)
        if len(waiting) > pool:
            waiting.pop(0)
        need = -(-n // 2)
        chosen, records = [], set()
        for candidate in waiting:
            record = record_of(str(candidate["__key__"]))
            if record not in records:
                chosen.append(candidate)
                records.add(record)
            if len(chosen) == need:
                break
        if len(chosen) < need:
            continue
        for item in chosen:
            waiting.remove(item)
        # Cut to the shortest segment, a whole number of 480-sample frames.
        length = min(int(item["input_wav_lens.pth"].reshape(-1)[0]) for item in chosen) // 480 * 480
        if length <= 0:
            n = draw_count()
            continue
        clean = [item["input_wav.pth"][..., :length].reshape(2, length).float() for item in chosen]
        noisy = [item["noisy_input_wav.pth"][..., :length].reshape(2, length).float() for item in chosen]
        keep = [torch.ones(2, dtype=torch.bool) for _ in chosen]
        if n % 2:
            keep[-1][int(torch.randint(2, (), generator=rng))] = False
        # The envelopes gate each segment's clean and degraded tracks alike; otherwise the segments run in parallel.
        if turn_taking > 0 and len(chosen) > 1 and float(torch.rand((), generator=rng)) < turn_taking:
            envelope = turn_envelopes(len(chosen), length, rng, min_block_s, boundary_overlap_s)
            clean = [c * e for c, e in zip(clean, envelope)]
            noisy = [x * e for x, e in zip(noisy, envelope)]
        mixture, targets, _ = stack_records(clean, noisy, keep, rng)
        wav = torch.zeros(slots, length)
        wav[:targets.size(0)] = targets
        present = torch.zeros(slots, dtype=torch.bool)
        present[:targets.size(0)] = True
        active = present.clone()
        for row in range(targets.size(0)):
            active[row] = speech_seconds(targets[row]) >= min_active_s
        yield {"__key__": "+".join(str(item["__key__"]) for item in chosen), "sr.index": 24000,
               "input_wav.pth": wav, "input_wav_lens.pth": torch.tensor([length]), "noisy_mixture.pth": mixture,
               "present.pth": present, "active.pth": active}
        n = draw_count()


def decode_rendered(sample: dict, slots: int) -> dict:
    """A pre-rendered sample (the undecoded targets.flac, mixture.flac and meta.json) as a record of stack_segments:
    the targets in the first rows of input_wav.pth [slots, N], N a whole number of 480-sample frames."""
    import io
    import json

    import soundfile

    targets, rate = soundfile.read(io.BytesIO(sample["targets.flac"]), dtype="float32", always_2d=True)
    mixture, mixture_rate = soundfile.read(io.BytesIO(sample["mixture.flac"]), dtype="float32")
    meta = json.loads(sample["meta.json"])
    if rate != 24000 or mixture_rate != 24000 or targets.shape[1] > slots:
        raise ValueError(f"{sample.get('__key__')}: expected 24 kHz and at most {slots} targets")
    length = min(len(targets), len(mixture)) // 480 * 480
    count = targets.shape[1]
    wav = torch.zeros(slots, length)
    wav[:count] = torch.from_numpy(targets[:length].T.copy())
    present = torch.zeros(slots, dtype=torch.bool)
    present[:count] = True
    active = torch.zeros(slots, dtype=torch.bool)
    active[:count] = torch.tensor([bool(flag) for flag in meta["active"]], dtype=torch.bool)
    return {"__key__": str(sample["__key__"]), "sr.index": 24000, "input_wav.pth": wav,
            "input_wav_lens.pth": torch.tensor([length]),
            "noisy_mixture.pth": torch.from_numpy(mixture[:length].copy()), "present.pth": present,
            "active.pth": active}


def rendered_stream(urls: list[str], slots: int, seed: int):
    """Endless pre-rendered samples: the shards split by rank and worker, reshuffled every pass (seed + pass)."""
    passes = 0
    while True:
        dataset = wds.WebDataset(urls, shardshuffle=100, detshuffle=True, seed=seed + passes,
                                 nodesplitter=wds.split_by_node, workersplitter=wds.split_by_worker, empty_check=False)
        count = 0
        for sample in dataset:
            count += 1
            yield decode_rendered(sample, slots)
        if count == 0:
            # A rank or worker with no shard would otherwise loop here forever and hang the collectives.
            raise ValueError(f"No pre-rendered sample for this rank and worker in {len(urls)} shards")
        passes += 1


# The streams of mix_sources, kept per worker process across the training loader's passes: WebDataset.repeat
# rebuilds the pipeline, which would otherwise restart every source at the same sample.
_SOURCE_STREAMS: dict = {}

# The choice generators of sources with choices, kept as the streams above are. mix_sources itself restarts its
# draws at every pass and draws the same for the workers of a rank; a small corpus chosen that way would be read by
# some ranks only.
_CHOICE_RNGS: dict = {}


def choose(index: int, source: dict, seed: int) -> int:
    """The position of the next choice of a source, by weight, from a generator of this source and worker that goes
    on across passes."""
    worker = wds.utils.pytorch_worker_info()[2]
    weights = tuple(choice["weight"] for choice in source["choices"])
    key = (index, weights, seed, worker)
    if key not in _CHOICE_RNGS:
        _CHOICE_RNGS[key] = random.Random(f"{seed}:choice:{index}:{worker}")
    return _CHOICE_RNGS[key].choices(range(len(weights)), weights=weights)[0]


def source_stream(index: int | str, urls: list[str], slots: int, seed: int):
    """The stream of a source (index i) or of one of its choices (index "i.k"), opened at its first draw."""
    key = (index, tuple(urls), slots, seed)
    if key not in _SOURCE_STREAMS:
        # The label is part of the seed: changing it changes the order every source is read in.
        _SOURCE_STREAMS[key] = rendered_stream(urls, slots, seed ^ zlib.crc32(f"shared-source-{index}".encode()))
    return _SOURCE_STREAMS[key]


def mix_sources(records, sources: list[dict], slots: int, seed: int):
    """Interleave the stacked records with the sources' samples: each output is the next sample of source i with
    probability sources[i]["fraction"], else the next stacked record. Ends with the stacked records."""
    rng = random.Random(seed)
    bounds = list(itertools.accumulate(float(s["fraction"]) for s in sources))
    upstream = iter(records)
    while True:
        # One draw per output: below the first fraction the first source, below the first two's sum the second.
        u = rng.random()
        index = next((i for i, bound in enumerate(bounds) if u < bound), None)
        if index is not None:
            source = sources[index]
            name, urls = index, source.get("urls")
            if source.get("choices"):
                # Which choice gives the sample is a separate draw, so the sources fall on the same outputs with
                # or without choices; every choice has its own stream.
                choice = choose(index, source, seed)
                name, urls = f"{index}.{choice}", source["choices"][choice]["urls"]
            yield next(source_stream(name, urls, slots, seed))
        else:
            try:
                yield next(upstream)
            except StopIteration:
                return


def collate_mixtures(records: list[dict]) -> dict:
    """Mixtures (stack_segments, decode_rendered) -> input_wav [B, S, N], input_wav_lens [B], present [B, S],
    active [B, S], noisy_mixture [B, N], zero padded to the longest, with sr and names."""
    lengths = [int(record["input_wav_lens.pth"].reshape(-1)[0]) for record in records]
    size = max(lengths)
    wav = torch.stack([torch.nn.functional.pad(record["input_wav.pth"].float(), (0, size - n))
                       for record, n in zip(records, lengths)])
    mixture = torch.stack([torch.nn.functional.pad(record["noisy_mixture.pth"].float(), (0, size - n))
                           for record, n in zip(records, lengths)])
    finite_or_raise(wav, "clean audio")
    finite_or_raise(mixture, "noisy mixture")
    return {"input_wav": wav, "input_wav_lens": torch.tensor(lengths),
            "present": torch.stack([record["present.pth"].bool() for record in records]),
            "noisy_mixture": mixture, "sr": 24000, "names": [str(record["__key__"]) for record in records],
            "active": torch.stack([record["active.pth"].bool() for record in records])}


def parse_sources(sources) -> list[dict]:
    """data.datamodule.single_speaker_sources as plain values with expanded shard lists: each source has a fraction
    of the training outputs and either urls or choices, two or more of {urls, weight}."""
    parsed = []
    for source in sources or []:
        source = dict(source)
        if set(source) not in ({"urls", "fraction"}, {"choices", "fraction"}):
            raise ValueError(f"A source has a fraction and either urls or choices, not {sorted(source)}")
        fraction = float(source["fraction"])
        if not 0.0 < fraction <= 1.0:
            raise ValueError("A source's fraction must be in (0, 1]")
        if "choices" in source:
            choices = [dict(choice) for choice in source["choices"]]
            if len(choices) < 2 or any(set(c) != {"urls", "weight"} or not float(c["weight"]) > 0 for c in choices):
                raise ValueError("choices are two or more of {urls, weight} with positive weights")
            where = {"choices": [{"urls": expand_urls(list(c["urls"])), "weight": float(c["weight"])}
                                 for c in choices]}
        else:
            where = {"urls": expand_urls(list(source["urls"]))}
        parsed.append({**where, "fraction": fraction})
    if sum(source["fraction"] for source in parsed) > 1.0 + 1e-9:
        raise ValueError("The sources' fractions must sum to at most 1")
    return parsed


class MixtureDataModule(LightningDataModule):
    """Training: stacked conversation segments and single-speaker samples (see the module docstring). Validation:
    the stacked segments of val_urls. The order of train_urls, of the sources and of their choices is part of the
    data order, as data_seed is."""

    def __init__(self, train_urls: list[str], val_urls: list[str], stack: dict, data_seed: str,
                 single_speaker_sources: list[dict] | None = None, batch_size: int = 1, num_workers: int = 0,
                 segment_seconds: float = 30, val_batch_size: int | None = None):
        super().__init__()
        self.train_urls = expand_urls(list(train_urls))
        self.val_urls = expand_urls(list(val_urls))
        self.batch_size = batch_size
        self.val_batch_size = batch_size if val_batch_size is None else val_batch_size
        self.num_workers = num_workers
        if segment_seconds <= 0:
            raise ValueError("segment_seconds must be positive")
        self.segment_seconds = segment_seconds
        if data_seed is None or str(data_seed) == "":
            raise ValueError("Set data.datamodule.data_seed: it names the training data order")
        self.data_seed = str(data_seed)
        # Plain values: the pipeline is pickled into spawned workers.
        self.stack = parse_stack(stack)
        self.sources = parse_sources(single_speaker_sources)

    def check_source_shards(self, workers: int) -> None:
        """Every rank and worker needs a shard of every source; one without a shard stops at its first draw."""
        world_size = wds.utils.pytorch_worker_info()[1]
        readers = world_size * max(1, workers)
        for index, source in enumerate(self.sources):
            parts = ([(f"{index}.{k}", c["urls"]) for k, c in enumerate(source["choices"])]
                     if source.get("choices") else [(index, source["urls"])])
            for name, urls in parts:
                if len(urls) < readers:
                    raise ValueError(f"Single-speaker source {name} has {len(urls)} shards for {world_size} ranks x "
                                     f"{max(1, workers)} workers")

    def loader(self, urls: list[str], training: bool):
        if not urls:
            raise ValueError("Set data.datamodule.train_urls and val_urls to prepared conversation shards")
        if training:
            # detshuffle reseeds every pass with seed + pass index.
            step = self.trainer.global_step if self.trainer is not None else 0
            seed = shard_seed(step, self.data_seed)
            rank = wds.utils.pytorch_worker_info()[0]
            print(f"[data] rank={rank} data_seed={self.data_seed} shard_seed={seed}", flush=True)
            shuffle = dict(shardshuffle=100, detshuffle=True, seed=seed)
        else:
            shuffle = dict(shardshuffle=False)
        nodesplitter = wds.split_by_node
        if not training and wds.utils.pytorch_worker_info()[1] > len(urls):
            # Fewer validation shards than ranks: split by node, some ranks would get none and wait forever in
            # validation's collectives. Every rank reads every shard instead (the logged mean is unchanged).
            nodesplitter = every_shard
        dataset = wds.WebDataset(urls, **shuffle, nodesplitter=nodesplitter, workersplitter=wds.split_by_worker,
                                 empty_check=True)
        dataset = dataset.map(conversation_members)
        dataset = dataset.decode(wds.autodecode.basichandlers)
        if training:
            # A record can hold 120 s of audio; keep the buffer small.
            dataset = dataset.shuffle(4, seed=sample_seed(step, "records", self.data_seed))
        dataset = dataset.compose(partial(split_records, seconds=self.segment_seconds))
        if training:
            # Mixes the segments of about four records.
            dataset = dataset.shuffle(4 * math.ceil(120 / self.segment_seconds),
                                      seed=sample_seed(step, "segments", self.data_seed))
        # Training: a seed per data_seed, rank and start step; validation: fixed.
        stack_seed = ((sample_seed(step, "stack", self.data_seed) or shard_seed(step, self.data_seed))
                      if training else zlib.crc32(b"validation-stack"))
        dataset = dataset.compose(partial(stack_segments, seed=stack_seed, **self.stack))
        if training and self.sources:
            dataset = dataset.compose(partial(mix_sources, sources=self.sources, slots=self.stack["slots"],
                                              seed=stack_seed))
        dataset = dataset.batched(self.batch_size if training else self.val_batch_size,
                                  collation_fn=collate_mixtures, partial=not training)
        # Without repetition, ranks with fewer records would end a DDP epoch before the others.
        dataset = dataset.repeat()
        workers = self.num_workers
        if training:
            self.check_source_shards(workers)
        else:
            rank, world_size, _, _ = wds.utils.pytorch_worker_info()
            shards = len(urls) if world_size > len(urls) else len(range(rank, len(urls), world_size))
            workers = min(workers, shards)
        options = {}
        if workers > 0:
            # CUDA and NCCL must not be inherited by forked workers; bounded prefetch (records are long).
            options = dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2)
        return wds.WebLoader(dataset, batch_size=None, num_workers=workers,
                             pin_memory=torch.cuda.is_available(), **options)

    def train_dataloader(self):
        return self.loader(self.train_urls, True)

    def val_dataloader(self):
        # Validation uses the training segment length, so both losses share one context length.
        return self.loader(self.val_urls, False)
