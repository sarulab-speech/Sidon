"""The degradation of one clean single-speaker track: the DialogueSidon2 producer's chain, seeded per track.

The stages, their order, their probability (0.5 each) and their parameters are those of the producer of the
conversation shards (scripts/dialoguesidon2/data/producer), whose legacy functions are imported from
producer/degradations.py: reverberation (RT60 ~ U(0.1, 1.0) s; the clean target becomes the direct path), additive
noise at SNR ~ U(-5, 20) dB, band limitation, clipping, mp3 and packet loss. Five things differ from the producer:

* every track is seeded (Python's `random` and PyTorch), so a track's degradation depends only on its seed, its
  audio and the noise files;
* packet loss works on a copy of the degraded signal, so it never zeroes the clean target;
* the clipping quantiles are taken over the samples that are not digital zero. A track of single-speaker units is
  digital zero between them, and quantiles over a whole track with little speech would be zero and silence it;
* the noise is one whole file per track, read from the noise shards in a seeded order (noise_samples), and repeated
  to the track's length. The producer draws random crops through a shuffled stream;
* an error of the mp3 encoder stops the run instead of returning the track unchanged.

A track is high-passed at 50 Hz and peak-normalised to 0.9 before the chain, as in the producer.

  from single import degrade
  clean, noisy, stages = degrade.degrade_24k(track, seed, degrade.noise_shards(noise_dir))
"""

from __future__ import annotations

import io
import random
import sys
import tarfile
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single import units  # noqa: E402

STAGES = ("rir", "noise", "band_limit", "clip", "codec", "packet_loss")
PROBABILITY = 0.5  # of every stage
RT60 = (0.1, 1.0)
CANDIDATE_SRS = [8000, 16000, 22050, 24000, 44100, 48000]
QSCALES = (10, 8, 4, 2, 1)


def noise_shards(root: Path) -> list[Path]:
    """The noise shards: every *.tar.gz below `root`, sorted. Their members are .flac or .wav files."""
    shards = sorted(Path(root).rglob("*.tar.gz"))
    if not shards:
        raise SystemExit(f"No *.tar.gz noise shards under {root}")
    return shards


def noise_samples(shards: list[Path], seed: int):
    """Noise files in a seeded random order, as the chain's noise stage expects them (first channel only)."""
    import soundfile
    import torch

    rng = random.Random(seed)
    while True:
        # A gzip tar is read from its start, so the files come after a short random skip instead of from a listing.
        skip, taken = rng.randrange(16), 0
        with tarfile.open(rng.choice(shards), mode="r|gz") as tar:
            for member in tar:
                if member.name.rsplit(".", 1)[-1] not in ("flac", "wav"):
                    continue
                if skip:
                    skip -= 1
                    continue
                audio, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32",
                                             always_2d=True)
                yield {"audio.flac": (torch.from_numpy(audio.T[:1].copy()), rate)}
                taken += 1
                if taken == 4:
                    break


def codec_effectors():
    import torchaudio

    return [torchaudio.io.AudioEffector(format="mp3", codec_config=torchaudio.io.CodecConfig(qscale=q))
            for q in QSCALES]


def mp3_encoded(sample: dict, codec, effectors: list, input_key: str, output_key: str) -> dict:
    """The producer's mp3 step (`codec`), which returns its input on an encoder error; here such an error stops the
    run, since it would otherwise pass unseen and leave the track without the step."""
    out = codec(sample, codec_effectors=effectors, input_key=input_key, output_key=output_key)
    if out is sample:
        raise RuntimeError("the mp3 encoder failed: torchaudio needs its FFmpeg extension with an mp3 encoder "
                           "(see the README's requirements)")
    return out


def clip_speech(sample: dict, input_key: str, output_key: str) -> dict:
    """The producer's clipping (two random draws, quantiles 0-0.1 and 0.9-1.0) with the quantiles taken over the
    samples that are not digital zero. Over a whole track, a speaker who talks in under about 10 % of it has a 0.9
    quantile of 0, and the clipping would silence the track."""
    import torch

    x, sr = sample[input_key]
    x = x.view(1, -1)
    min_q, max_q = random.uniform(0.0, 0.1), random.uniform(0.9, 1.0)
    v = x.reshape(-1).numpy()
    voiced = v[np.abs(v) > 1e-6]
    lo, hi = np.quantile(voiced if voiced.size >= 1000 else v, [min_q, max_q])
    y = torch.from_numpy(np.clip(v, lo, hi).astype(v.dtype)).view(1, -1)
    return sample | {output_key: (y, sr)}


def degrade_track(track, sr: int, noise_iter, seed: int):
    """One clean track [N] (a torch tensor) -> (clean target [N], degraded track [N], the stages applied),
    deterministic in the seed. noise_iter yields the noise files (noise_samples)."""
    import torch

    from producer import degradations as dg  # needs pyroomacoustics and torchaudio's FFmpeg extension
    from sidon.data.preprocess.webdataset_datamodule import lowcut, normalize

    random.seed(seed)
    torch.manual_seed(seed)
    sample = {"audio": (track.float().view(1, -1), sr)}
    sample = lowcut(sample, input_key="audio", cutoff=50)
    sample = normalize(sample, input_key="audio", output_key="audio")
    sample = {"clean": sample["audio"], "noisy": sample["audio"]}
    steps = {
        "rir": partial(dg.convolve_rir_pra, input_key="clean", direct_key="clean", reverb_key="noisy",
                       rt60_min_max=RT60),
        "noise": partial(dg.add_non_parametric_noise, input_key="noisy", output_key="noisy", noise_ds=noise_iter),
        "band_limit": partial(dg.band_limit, candidate_srs=CANDIDATE_SRS, input_key="noisy", output_key="noisy"),
        "clip": partial(clip_speech, input_key="noisy", output_key="noisy"),
        "codec": partial(mp3_encoded, codec=dg.codec, effectors=codec_effectors(), input_key="noisy",
                         output_key="noisy"),
        "packet_loss": partial(dg.packet_loss, input_key="noisy", output_key="noisy"),
    }
    applied = []
    for stage in STAGES:
        # One random.random() per stage, in order, as the producer's random_apply draws them.
        if random.random() < PROBABILITY:
            if stage == "packet_loss":
                # "clean" and "noisy" are one tensor until a stage replaces "noisy"; the legacy packet loss
                # writes in place, so without this copy it would also zero the clean target.
                x, rate = sample["noisy"]
                sample = sample | {"noisy": (x.clone(), rate)}
            sample = steps[stage](sample)
            applied.append(stage)
    clean, noisy = sample["clean"][0].reshape(-1), sample["noisy"][0].reshape(-1)
    n = track.numel()
    # The legacy band limitation and codec may change the length by a few samples.
    return clean[:n], torch.nn.functional.pad(noisy, (0, max(0, n - noisy.numel())))[:n], applied


def degrade_24k(track: np.ndarray, seed: int, shards: list[Path]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """A clean 24 kHz track -> (clean target, degraded track, the stages applied) at 24 kHz, each peak-normalised
    to 0.9 and of the input's length. The chain runs at 48 kHz, the rate of the producer's sources."""
    import torch
    import torchaudio

    from sidon.data.preprocess.webdataset_datamodule import normalize

    x48 = torchaudio.functional.resample(torch.from_numpy(track).view(1, -1), units.SR, units.SOURCE_SR).reshape(-1)
    target, degraded, applied = degrade_track(x48, units.SOURCE_SR, noise_samples(shards, seed), seed)
    out = []
    for wav in (target, degraded):
        wav = torchaudio.functional.resample(wav.view(1, -1), units.SOURCE_SR, units.SR)
        normalized = normalize({"a": (wav, units.SR)}, input_key="a", output_key="a")["a"][0]
        out.append(normalized.reshape(-1).numpy()[: len(track)])
    return out[0], out[1], list(applied)


def flac(x: np.ndarray) -> bytes:
    """x ([N] or [N, channels], float) as a 24 kHz 16-bit FLAC."""
    import soundfile

    stream = io.BytesIO()
    soundfile.write(stream, np.clip(x, -1, 32767 / 32768), units.SR, format="FLAC", subtype="PCM_16")
    return stream.getvalue()
