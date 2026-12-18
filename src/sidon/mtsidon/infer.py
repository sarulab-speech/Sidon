"""Restore every speaker of a recording into one 24 kHz file per speaker, or one target speaker.

  python -m sidon.mtsidon.infer --model <release dir or .ckpt> --output-dir out/ a.wav b.flac ...
  python -m sidon.mtsidon.infer --model <release dir> --output-dir out/ --speakers 2 dialogue.wav
  python -m sidon.mtsidon.infer --model <release dir> --output-dir out/ --enrollment target.wav mixture.wav

Each input is mixed to mono, scaled to a peak of 0.9 and resampled to 24 kHz. With --match-input-level the
separated tracks of a recording are scaled together so that, summed, they have the input recording's RMS
level; relative levels between speakers are unchanged.

Inputs of at most 120 s take one pass, as in the released model's evaluations. The frozen diarizer runs once over
the whole input, and one model pass restores each speaker:
- by default the speakers the diarizer detects (more than 1 s of activity above 0.5; the four most active if more), in
  order of arrival; if it detects nobody, its most active channel (separate_window);
- with --speakers N, the N most active channels, whatever their amount of speech (separate_known);
- with --enrollment, the one speaker of the enrollment utterance (extract_target): the enrollment and 0.5 s of silence
  are prepended at the diarizer's input, and the channel most active over the enrollment gives the target's activity
  in the mixture. If that channel has under 1 s of speech in the mixture, the detected speakers are restored and the
  track closest to the enrollment in WavLM-SV cosine similarity is taken.

Longer inputs (separate_recording) were not part of those evaluations. One streaming pass of the diarizer over
the whole recording names the speakers (a channel keeps its speaker); the recording is cut into 30-s windows, each
window restores its detected speakers, and each speaker's latents are joined on the timeline and decoded. --speakers
and --enrollment are for inputs of at most 120 s.

Writes <stem>_speaker<k>.wav (or <stem>_target.wav with --enrollment).
"""

import argparse
from pathlib import Path

import torch
import torchaudio
from torch import Tensor

from sidon.dialoguesidon2.infer import prepare
from sidon.model.mtsidon.speaker_kernel import HOP, MIN_SPEECH_S, SR, at_frames, detected_activity, fit_frames, union

FRAMES_PER_SECOND = SR // HOP
MAX_SECONDS = 120.0
TEN_MS = SR // 100  # 24 kHz samples per diarizer probability frame
DIARIZER_FRAME = 1920  # 80 ms at 24 kHz: the diarizer's encoder frame
ANCHOR_GAP_S = 0.5
ANCHOR_MAX_ENROLLMENT_S = 20.0
VERIFIER_RATE = 16000
SILENCE_SECONDS = 10


def _features(model, wave: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor]:
    """wave [N] at 24 kHz -> the row [1, N] on the model's device, its length, input features and output lengths."""
    from sidon.dialoguesidon2.audio import extract_features

    row = wave[None].to(model.device)
    lengths = torch.tensor([row.size(-1)], device=model.device)
    inputs, output_lengths = extract_features(row, lengths, SR)
    return row, lengths, inputs, output_lengths


# ---- one pass: inputs of at most 120 s ----

@torch.inference_mode()
def separate_window(model, wave: Tensor) -> tuple[Tensor, bool]:
    """wave [N] at 24 kHz (at most 120 s) -> the tracks [K, N] of the detected speakers with more than MIN_SPEECH_S
    of activity (a score above 0.5), in order of arrival, and whether there is none: then K = 1, the diarizer's most
    active channel with no minimum of speech."""
    row, lengths, inputs, output_lengths = _features(model, wave)
    waves, scores, _ = model.separate_detected(inputs, output_lengths, (row, lengths, SR))
    kept = scores[0] > 0.5  # more than MIN_SPEECH_S of activity
    if bool(kept.any()):
        return waves[0, kept, :wave.size(-1)].float().cpu(), False
    probabilities = model.diarizer.speaker_probabilities(row, SR)
    target, background, _ = detected_activity(probabilities[0].float(), inputs["input_features"].size(1),
                                              min_speech_s=0.0, limit=1)
    out = model.restore(inputs, output_lengths, target[None], background[None])
    return out[0, :, :wave.size(-1)].float().cpu(), True


@torch.inference_mode()
def separate_known(model, wave: Tensor, speakers: int) -> Tensor:
    """wave [N] at 24 kHz (at most 120 s) with a known speaker count -> [speakers, N], the diarizer's most active
    channels in order of arrival."""
    row, lengths, inputs, output_lengths = _features(model, wave)
    waves, _ = model.separate_top(inputs, output_lengths, (row, lengths, SR), speakers)
    return waves[0, :, :wave.size(-1)].float().cpu()


class SpeakerVerifier:
    """Speaker embeddings for choosing among restored tracks: WavLM-SV x-vectors, unit norm."""

    def __init__(self, device, name: str = "microsoft/wavlm-base-plus-sv"):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        self.extractor = AutoFeatureExtractor.from_pretrained(name)
        self.model = WavLMForXVector.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def embed(self, wave16: Tensor) -> Tensor:
        """A mono waveform [N] at 16 kHz -> its embedding [D] on the CPU."""
        inputs = self.extractor(wave16.numpy(), sampling_rate=VERIFIER_RATE, return_tensors="pt", padding=True)
        out = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).embeddings
        return torch.nn.functional.normalize(out.float(), dim=-1)[0].cpu()


def anchor_prefix(enrollment_samples: int) -> int:
    """Samples before the mixture at the diarizer's input: the enrollment and ANCHOR_GAP_S of silence, rounded up to
    the diarizer's 80-ms frame, so that the mixture stays on its frame grid."""
    size = enrollment_samples + int(round(ANCHOR_GAP_S * SR))
    return -(-size // DIARIZER_FRAME) * DIARIZER_FRAME


def anchored_activity(probabilities: Tensor, enrollment_samples: int, prefix: int, mixture_samples: int,
                      frames: int) -> tuple[Tensor, Tensor, dict]:
    """Diarizer probabilities [t10, n] of [enrollment, silence, mixture] -> (target [frames], background [frames],
    record): the channel most active over the enrollment's frames, its activity over the mixture's frames at 20 ms,
    and the maximum of the other channels as the background."""
    means = probabilities[: max(1, enrollment_samples // TEN_MS)].mean(0)
    anchor = int(means.argmax())
    start = prefix // TEN_MS
    pairs = at_frames(probabilities[start: start + -(-mixture_samples // TEN_MS)][None])[0]  # [n, t20]
    target = pairs[anchor]
    rest = [pairs[k] for k in range(pairs.size(0)) if k != anchor]
    background = union(torch.stack(rest), 0) if rest else torch.zeros_like(target)
    record = {"channel": anchor, "enrollment_activity": float(means[anchor]),
              "target_seconds": float((target > 0.5).sum()) * HOP / SR}
    return fit_frames(target, frames), fit_frames(background, frames), record


@torch.inference_mode()
def extract_target(model, wave: Tensor, enrollment: Tensor, enrollment_rate: int,
                   verifier: SpeakerVerifier | None = None) -> tuple[Tensor, dict]:
    """Enrollment anchoring. wave [N]: the mixture at 24 kHz (prepared, at most 120 s); enrollment [M]: the mono
    enrollment utterance as read, at enrollment_rate. Returns the target's track [N] at 24 kHz and a record
    {"mode": "anchor" | "select", ...}. The selection among the detected speakers needs a SpeakerVerifier; it is
    built on the model's device when not given."""
    row, lengths, inputs, output_lengths = _features(model, wave)
    anchor = prepare(enrollment, enrollment_rate)[:, :int(ANCHOR_MAX_ENROLLMENT_S * SR)]
    prefix = anchor_prefix(anchor.size(-1))
    joined = torch.zeros(1, prefix + wave.size(-1))
    joined[:, :anchor.size(-1)] = anchor
    joined[:, prefix:] = wave
    probabilities = model.diarizer.speaker_probabilities(joined.to(model.device), SR)[0].float()
    target, background, record = anchored_activity(probabilities, anchor.size(-1), prefix, wave.size(-1),
                                                   inputs["input_features"].size(1))
    if record["target_seconds"] >= MIN_SPEECH_S:
        out = model.restore(inputs, output_lengths, target[None, None], background[None, None])
        return out[0, 0, :wave.size(-1)].float().cpu(), {"mode": "anchor", **record}
    track, selection = select_target(model, wave, enrollment, enrollment_rate, verifier)
    return track, {**selection, **record}


@torch.inference_mode()
def select_target(model, wave: Tensor, enrollment: Tensor, enrollment_rate: int,
                  verifier: SpeakerVerifier | None = None) -> tuple[Tensor, dict]:
    """Selection by speaker verification: the detected speakers of wave [N] (24 kHz, at most 120 s) are restored
    (separate_window) and the track with the highest cosine similarity to the enrollment's embedding is returned,
    with a record {"mode": "select", "cosines", "choice", "nobody_detected"}. enrollment [M]: mono, as read."""
    verifier = verifier or SpeakerVerifier(model.device)
    tracks, fallback = separate_window(model, wave)
    reference = enrollment.float() if enrollment_rate == VERIFIER_RATE else \
        torchaudio.functional.resample(enrollment.float(), enrollment_rate, VERIFIER_RATE)
    e = verifier.embed(reference)
    cosines = [float(e @ verifier.embed(track)) for track in torchaudio.functional.resample(tracks, SR, VERIFIER_RATE)]
    choice = max(range(len(cosines)), key=cosines.__getitem__)
    return tracks[choice], {"mode": "select", "cosines": cosines, "choice": choice, "nobody_detected": fallback}


# ---- any length ----

@torch.inference_mode()
def diarize(model, wave: Tensor, sample_rate: int, *, refresh_cache: bool = True) -> Tensor:
    """One streaming pass of the diarizer over a whole mono recording [N] -> speaker probabilities [t10, n_spk] at
    10 ms on the CPU. Pass refresh_cache=False for the original NeMo cache scoring."""
    from sidon.model.mtsidon.sortformer_streaming import StreamingConfig, stream_probabilities

    sortformer = model.diarizer.sortformer
    rate = sortformer.cfg.sample_rate
    wave16 = wave.float() if sample_rate == rate else torchaudio.functional.resample(wave.float(), sample_rate, rate)
    peak = wave16.abs().max()
    wave16 = wave16 / peak * 0.9 if peak > 0 else wave16
    config = StreamingConfig(refresh_cache=refresh_cache)
    return stream_probabilities(sortformer, wave16.to(model.device), sc=config).float().cpu()


def plan_windows(duration_s: float, window_s: float = 30.0, hop_s: float = 30.0) -> list[float]:
    """Window starts (seconds, multiples of 20 ms) of window_s windows every hop_s; the last ends at the recording's
    end (its start moved back, keeping window_s). A recording shorter than one window gets one window at 0."""
    # In whole 20-ms frames, so that rounding cannot leave the last frame uncovered.
    total = int(duration_s * FRAMES_PER_SECOND + 1e-6)
    window, hop = round(window_s * FRAMES_PER_SECOND), max(1, round(hop_s * FRAMES_PER_SECOND))
    if total <= window:
        return [0.0]
    starts = list(range(0, total - window, hop))
    if total - window > starts[-1]:
        starts.append(total - window)
    return [s / FRAMES_PER_SECOND for s in starts]


@torch.inference_mode()
def silence_latent(model) -> Tensor:
    """[D] the standardized latent of digital silence: the mean over the interior frames (the middle 80 %) of a
    SILENCE_SECONDS zero waveform through the SSL-VAE encoder, with seeded posterior draws."""
    from sidon.dialoguesidon2.audio import extract_features

    samples = SILENCE_SECONDS * SR
    wave = torch.zeros(1, samples, device=model.device)
    inputs, _ = extract_features(wave, torch.tensor([samples], device=model.device), SR)
    with model.vae.posterior_draws("silence", SILENCE_SECONDS):
        z, frames = model.vae.encode(inputs)
    count = int(frames[0])
    return z[0, count // 10:count - count // 10].float().mean(0)


@torch.inference_mode()
def window_latents(model, wave: Tensor, probabilities: Tensor, starts_s: list[float], window_s: float = 30.0
                   ) -> list[tuple[int, list[int], Tensor | None]]:
    """wave [N] at 24 kHz and the whole recording's probabilities [t10, n_spk] -> per window (its first latent frame,
    the channels of its detected speakers, their standardized latents [K, T, D] or None for no speaker). Each window
    is scaled to a peak of 0.9 and selects its speakers as separate_window does, on its slice of the probabilities."""
    windows = []
    size = int(round(window_s * SR))
    for start_s in starts_s:
        a = int(round(start_s * SR))
        piece = wave[a:a + size]
        peak = piece.abs().max()
        _, _, inputs, _ = _features(model, piece / peak * 0.9 if peak > 0 else piece)
        p0 = int(round(start_s * 100))
        probs = probabilities[p0:p0 + int(round(window_s * 100))].to(model.device).float()
        target, background, score, channels = detected_activity(probs, inputs["input_features"].size(1),
                                                                limit=model.max_speakers, return_channels=True)
        kept = score > 0.5  # as separate_window: more than MIN_SPEECH_S of activity
        target, background, channels = target[kept], background[kept], channels[kept]
        start = int(round(start_s * FRAMES_PER_SECOND))
        if target.size(0) == 0:
            windows.append((start, [], None))
            continue
        latent, _ = model.predict_latents(inputs, target[None], background[None])
        windows.append((start, channels.tolist(), latent[0]))
    return windows


@torch.inference_mode()
def join_windows(model, windows: list[tuple[int, list[int], Tensor | None]], frames: int) -> dict[int, Tensor]:
    """channel -> its standardized latent over the whole recording [frames, D]. Frame f of a channel is taken from the
    window owning f (overlaps are split at their middles), else from any window that restored the channel there, else
    it is the silence latent."""
    device = model.device
    starts = [start for start, _, _ in windows]
    window_frames = max((latent.size(1) for _, _, latent in windows if latent is not None), default=0)
    bounds = []
    for k, start in enumerate(starts):
        lo = 0 if k == 0 else (start + starts[k - 1] + window_frames) // 2
        hi = frames if k + 1 == len(starts) else (starts[k + 1] + start + window_frames) // 2
        bounds.append((lo, hi))
    silence = None
    out = {}
    for c in sorted({c for _, channels, _ in windows for c in channels}):
        z = torch.zeros(frames, model.vae.dim, device=device)
        have = torch.zeros(frames, dtype=torch.bool, device=device)
        owned = torch.zeros(frames, dtype=torch.bool, device=device)
        for (start, channels, latent), (lo, hi) in zip(windows, bounds):
            if c not in channels:
                continue
            row = latent[channels.index(c)]
            span = torch.arange(start, start + row.size(0), device=device)
            own = (span >= lo) & (span < hi)
            z[span[own]] = row[own]
            owned[span[own]] = True
            spare = ~owned[span] & ~have[span]
            z[span[spare]] = row[spare]
            have[span] = True
        if not bool(have.all()):
            silence = silence_latent(model) if silence is None else silence
            z = torch.where(have[:, None], z, silence[None])
        out[c] = z
    return out


@torch.inference_mode()
def decode_latent(model, latent: Tensor, chunk: int = 1500, context: int = 25) -> Tensor:
    """A standardized latent [frames, D] -> its waveform [frames * 480] at 24 kHz on the CPU, decoded in pieces of
    `chunk` frames with `context` frames on both sides (the decoder's receptive field is about 11 frames each way)."""
    frames = latent.size(0)
    out = torch.zeros(frames * HOP)
    for a in range(0, frames, chunk):
        lo, hi = max(0, a - context), min(frames, a + chunk + context)
        z = model.vae.decoder_input(latent[lo:hi])[None].transpose(1, 2)
        wave = model.vae.decoder(z).squeeze(1)[0].float().cpu()
        keep = wave[(a - lo) * HOP:(a - lo + min(chunk, frames - a)) * HOP]
        out[a * HOP:a * HOP + keep.numel()] = keep
    return out


@torch.inference_mode()
def separate_recording(model, wave: Tensor, probabilities: Tensor | None = None, window_s: float = 30.0,
                       hop_s: float = 30.0, *, refresh_cache: bool = True
                       ) -> tuple[dict[int, Tensor], list[tuple[float, list[int]]]]:
    """A recording of any length. wave [N] at 24 kHz; probabilities: diarize(model, wave, 24000), computed here when
    not given. Returns channel -> track (the recording's length cut to whole 20-ms frames) for every channel some
    window restored, and per window its start in seconds and its channels."""
    samples = wave.numel() // HOP * HOP
    if samples < SR:
        raise ValueError("The input is shorter than 1 s")
    wave = wave[:samples]
    if probabilities is None:
        probabilities = diarize(model, wave, SR, refresh_cache=refresh_cache)
    starts = plan_windows(samples / SR, window_s, hop_s)
    windows = window_latents(model, wave, probabilities, starts, window_s)
    latents = join_windows(model, windows, samples // HOP)
    tracks = {c: decode_latent(model, z)[:samples] for c, z in latents.items()}
    return tracks, [(float(s), channels) for s, (_, channels, _) in zip(starts, windows)]


def arrival_order(probabilities: Tensor, channels: list[int]) -> list[int]:
    """Channels in order of their first probability above 0.5 in the recording."""
    def first(c: int) -> int:
        above = (probabilities[:, c] > 0.5).nonzero()
        return int(above[0]) if above.numel() else probabilities.size(0)

    return sorted(channels, key=lambda c: (first(c), c))


def reference_waveform(wave: Tensor, sample_rate: int) -> Tensor:
    """The raw input as 24 kHz mono on the CPU, without the peak scaling used for the model."""
    wave = wave.detach().float().cpu()
    if wave.ndim == 1:
        wave = wave.unsqueeze(0)
    if wave.ndim != 2:
        raise ValueError("Expected audio of shape (channels, samples) or (samples,)")
    wave = wave.mean(dim=0)
    if sample_rate != SR:
        wave = torchaudio.functional.resample(wave, sample_rate, SR)
    return wave


def match_mixture_level(tracks: Tensor, mixture: Tensor) -> Tensor:
    """Scale [K, N] tracks by one gain so their sum has the RMS of the mixture [N or 1, N]."""
    if tracks.numel() == 0 or mixture.numel() == 0:
        return tracks
    length = min(tracks.size(-1), mixture.numel())
    if length == 0:
        return tracks
    out_sum = tracks[..., :length].sum(dim=0).float()
    reference = mixture[..., :length].to(device=out_sum.device, dtype=torch.float32)
    out_rms = out_sum.square().mean().sqrt()
    reference_rms = reference.square().mean().sqrt()
    if not bool(torch.isfinite(out_rms)) or not bool(torch.isfinite(reference_rms)):
        return tracks
    if out_rms <= 0 or reference_rms <= 0:
        return tracks
    return tracks * (reference_rms / out_rms).to(dtype=tracks.dtype)


def separate(model, wave: Tensor, sample_rate: int, speakers: int | None = None, *,
             refresh_cache: bool = True, match_input_level: bool = False) -> Tensor:
    """[C, N] or [N] audio at sample_rate -> the speakers' tracks [K, N24] at 24 kHz, in order of arrival: one pass
    for inputs of at most 120 s (detected speakers, or the `speakers` most active channels), separate_recording for
    longer ones. K can be 0 for a long recording in which no window detects a speaker. With match_input_level, all
    tracks are scaled together so they sum to the RMS of the raw input (before its peak normalization)."""
    raw = wave
    wave = prepare(wave, sample_rate)[0]
    if wave.numel() <= MAX_SECONDS * SR:
        tracks = separate_known(model, wave, speakers) if speakers else separate_window(model, wave)[0]
    elif speakers:
        raise ValueError(f"A known speaker count is for inputs of at most {MAX_SECONDS:g} s")
    else:
        probabilities = diarize(model, wave, SR, refresh_cache=refresh_cache)
        tracks, _ = separate_recording(model, wave, probabilities)
        order = arrival_order(probabilities, list(tracks))
        tracks = torch.stack([tracks[c] for c in order]) if order else torch.zeros(0, wave.numel() // HOP * HOP)
    if match_input_level:
        tracks = match_mixture_level(tracks, reference_waveform(raw, sample_rate))
    return tracks


def main(argv: list[str] | None = None) -> None:
    from sidon.mtsidon.release import load_model

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="release directory or training checkpoint")
    parser.add_argument("--diarizer", type=Path, help="Nemotron-3-Diarization.nemo (default: the release "
                                                      "directory's, else downloaded from the hub)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ssl-attention", choices=("relative_key", "w2vbert_fast"),
                        help="attention backend for a release directory (default: the release's; w2vbert_fast "
                             "needs the w2v-bert-fast package and CUDA, and is the backend the released model was "
                             "trained and evaluated with)")
    parser.add_argument("--no-refresh-cache", dest="refresh_cache", action="store_false",
                        help="use the original speaker cache on recordings longer than 120 s")
    parser.add_argument("--speakers", type=int, help="known speaker count (inputs of at most 120 s)")
    parser.add_argument("--enrollment", type=Path, help="enrollment utterance of the one speaker to extract")
    parser.add_argument("--match-input-level", action="store_true",
                        help="scale the speaker tracks together so they sum to the input recording's RMS level "
                             "(multi-speaker separation only)")
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.speakers is not None and args.speakers < 1:
        parser.error("--speakers must be positive")
    if args.speakers and args.enrollment:
        parser.error("--speakers and --enrollment exclude each other")
    if args.match_input_level and args.enrollment:
        parser.error("--match-input-level is not available with --enrollment")
    model = load_model(args.model, args.device, args.diarizer, args.ssl_attention)
    enrollment = verifier = None
    if args.enrollment:
        enrollment, enrollment_rate = torchaudio.load(str(args.enrollment))
        enrollment = enrollment.mean(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        wave, rate = torchaudio.load(str(path))
        if wave.numel() == 0:
            parser.error(f"{path} is empty")
        if enrollment is not None:
            mixture = prepare(wave, rate)[0]
            if mixture.numel() > MAX_SECONDS * SR:
                parser.error(f"--enrollment is for inputs of at most {MAX_SECONDS:g} s")
            verifier = verifier or SpeakerVerifier(model.device)
            track, record = extract_target(model, mixture, enrollment, enrollment_rate, verifier)
            torchaudio.save(str(args.output_dir / f"{path.stem}_target.wav"), track[None], SR)
            print(f"{path} -> {args.output_dir}/{path.stem}_target.wav ({record['mode']})")
            continue
        tracks = separate(model, wave, rate, args.speakers, refresh_cache=args.refresh_cache,
                          match_input_level=args.match_input_level)
        for k, track in enumerate(tracks):
            torchaudio.save(str(args.output_dir / f"{path.stem}_speaker{k + 1}.wav"), track[None], SR)
        print(f"{path} -> {len(tracks)} speaker(s) in {args.output_dir} ({tracks.size(-1) / SR:.2f} s)")


if __name__ == "__main__":
    main()
