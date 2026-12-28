"""Streaming Sortformer for recordings of any length: the chunk loop with the FIFO / speaker-cache update and the
cache compression (AOSC) to track speakers across chunks on the eight output channels.

Copied from nemotron-diar-trt 0.1.0 (https://github.com/Wataru-Nakata/nemotron-diar-trt, Apache-2.0;
src/nemotron_diar_trt/streaming.py and the streaming fields of config.py), which follows NVIDIA NeMo's synchronous
`forward_streaming` (sortformer_diar_models.py) and `SortformerModules.streaming_update` / `_compress_spkcache` step
for step (NeMo is Apache-2.0). Changes: it runs on sortformer.SortformerModel, the compression settings come in
CompressionConfig, and a full speaker cache can give extra priority to recent clean frames. The CUDA-graph runner and
TensorRT paths are not copied. Licensed under the Apache License 2.0 (LICENSES/Apache-2.0.txt).

stream_probabilities(model, waveform at 16 kHz) -> [T, n_spk] at 10 ms. With the default 30.4-s configuration a
recording of at most chunk_len encoder frames (27.2 s) takes one step and equals the offline
Diarizer.speaker_probabilities; longer recordings differ by construction (streaming context).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .sortformer import SortformerModel


@dataclass(frozen=True)
class StreamingConfig:
    """Streaming settings in encoder frames (80 ms); the default is the 30.4-s configuration."""

    chunk_len: int = 340
    chunk_left_context: int = 0
    chunk_right_context: int = 40
    fifo_len: int = 40
    spkcache_len: int = 264
    spkcache_update_period: int = 300
    refresh_cache: bool = True  # protect speaker continuity once every cache slot is occupied

    def __post_init__(self):
        if min(self.chunk_len, self.spkcache_len, self.spkcache_update_period) < 1:
            raise ValueError("chunk_len, spkcache_len and spkcache_update_period must be positive")
        if min(self.chunk_left_context, self.chunk_right_context, self.fifo_len) < 0:
            raise ValueError("contexts and fifo_len must be non-negative")


@dataclass(frozen=True)
class CompressionConfig:
    """The speaker-cache compression settings of Nemotron-3-Diarization (nemotron-diar-trt ModelConfig)."""

    spkcache_sil_frames_per_spk: int = 1
    pred_score_threshold: float = 0.25
    scores_boost_latest: float = 0.05
    strong_boost_rate: float = 0.75
    weak_boost_rate: float = 1.5
    min_pos_scores_rate: float = 0.5
    max_index: int = 99999


@dataclass
class StreamingState:
    spkcache: Tensor  # [B, S, D] pre-encoded embeddings (before embed_norm)
    fifo: Tensor  # [B, F, D]
    spkcache_preds: Tensor | None = None  # [B, S, n_spk], kept from the last compression
    compressed: bool = False

    @classmethod
    def empty(cls, batch: int, d_model: int, device) -> "StreamingState":
        return cls(torch.zeros(batch, 0, d_model, device=device), torch.zeros(batch, 0, d_model, device=device))


def chunk_plan(n_frames: int, sc: StreamingConfig, factor: int) -> list[tuple[int, int, int, int]]:
    """(start, end, left_offset, right_offset) in feature frames for each step (NeMo streaming_feat_loader)."""
    plan, stt, end = [], 0, 0
    while end < n_frames:
        left = min(sc.chunk_left_context * factor, stt)
        end = min(stt + sc.chunk_len * factor, n_frames)
        right = min(sc.chunk_right_context * factor, n_frames - end)
        plan.append((stt, end, left, right))
        stt = end
    return plan


def downsample_preds(preds: Tensor, factor: int) -> Tensor:
    """Mean of each `factor` consecutive 10 ms frames -> encoder rate (partial last window kept)."""
    return F.avg_pool1d(preds.transpose(1, 2), kernel_size=factor, stride=factor, ceil_mode=True,
                        count_include_pad=False).transpose(1, 2)


def _log_pred_scores(preds: Tensor, cc: CompressionConfig) -> Tensor:
    log_probs = torch.log(torch.clamp(preds, min=cc.pred_score_threshold))
    log_1_probs = torch.log(torch.clamp(1.0 - preds, min=cc.pred_score_threshold))
    log_1_probs_sum = log_1_probs.sum(dim=2).unsqueeze(-1).expand(-1, -1, preds.shape[2])
    return log_probs - log_1_probs + log_1_probs_sum - math.log(0.5)


def _disable_low_scores(preds: Tensor, scores: Tensor, min_pos_scores_per_spk: int) -> Tensor:
    is_speech = preds > 0.5
    scores = torch.where(is_speech, scores, float("-inf"))
    is_pos = scores > 0
    replace = (~is_pos) & is_speech & (is_pos.sum(dim=1).unsqueeze(1) >= min_pos_scores_per_spk)
    return torch.where(replace, float("-inf"), scores)


def _boost_topk_scores(scores: Tensor, n_boost_per_spk: int, scale_factor: float) -> Tensor:
    _, idx = torch.topk(scores, n_boost_per_spk, dim=1, largest=True, sorted=False)
    boosted = torch.gather(scores, 1, idx) - scale_factor * math.log(0.5)
    return scores.scatter(1, idx, boosted)


def _refresh_scores(scores: Tensor, preds: Tensor, length: int, history: int) -> None:
    """Give recent clean frames a chance against a full history of near-certain predictions.

    Cache entries keep their original confidence across compressions. Once every channel has been
    used, old high scores can keep all examples of the current voice out for many minutes.
    Change only the ranking, preserving the stored predictions, speaker order and total cache size.
    """
    past, recent = scores[:, :length], scores[:, length:]
    full = (preds[:, :length].amax(1) > 0.5).all(-1)[:, None, None]
    # Before the normal recency bonus, a positive log score requires clear single-speaker
    # evidence. Add half a bit in log space. Weak or overlapping frames get no extra weight.
    refresh = full & (recent > 0)
    # When new speech competes for this channel, also favor its best old examples.
    # Otherwise a single long turn can evict evidence needed when a speaker returns.
    if history:
        best, idx = past.topk(history, dim=1, sorted=False)
        keep = refresh.any(dim=1, keepdim=True) & (best > 0)
        past.scatter_(1, idx, torch.where(keep, best + math.log(2.0), best))
    recent.copy_(torch.where(refresh, recent + math.log(2.0) / 2, recent))


def select_spkcache(preds: Tensor, spkcache_len: int, cc: CompressionConfig, *,
                    refresh: bool = False) -> tuple[Tensor, Tensor]:
    """Frame indices [B, spkcache_len] to keep (speaker-major, time order within a speaker) and which of them
    are silence slots, from predictions [B, n, n_spk] (n > spkcache_len)."""
    batch, _, n_spk = preds.shape
    per_spk = spkcache_len // n_spk - cc.spkcache_sil_frames_per_spk
    strong = math.floor(per_spk * cc.strong_boost_rate)
    weak = math.floor(per_spk * cc.weak_boost_rate)
    min_pos = math.floor(per_spk * cc.min_pos_scores_rate)

    scores = _disable_low_scores(preds, _log_pred_scores(preds, cc), min_pos)
    if refresh:
        _refresh_scores(scores, preds, spkcache_len, history=per_spk // 2)
    if cc.scores_boost_latest > 0:  # newly added frames (position-based, as in NeMo)
        scores[:, spkcache_len:, :] += cc.scores_boost_latest
    scores = _boost_topk_scores(scores, strong, 2)  # each speaker gets at least `strong` frames
    scores = _boost_topk_scores(scores, weak, 1)  # no speaker dominates
    sil = cc.spkcache_sil_frames_per_spk
    if sil > 0:  # silence slots at the end of each speaker block
        scores = torch.cat([scores, torch.full((batch, sil, n_spk), float("inf"), device=scores.device)], dim=1)

    n_frames_sil = scores.shape[1]
    flat = scores.permute(0, 2, 1).reshape(batch, -1)  # speaker-major
    values, idx = torch.topk(flat, spkcache_len, dim=1, sorted=False)
    idx = torch.where(values != float("-inf"), idx, cc.max_index)
    idx, _ = torch.sort(idx, dim=1)  # speaker blocks in order, frames in time order within a block
    disabled = idx == cc.max_index
    idx = torch.remainder(idx, n_frames_sil)
    disabled = disabled | (idx >= n_frames_sil - sil)
    return torch.where(disabled, 0, idx), disabled


def compress_spkcache(emb_seq: Tensor, preds: Tensor, sil_emb: Tensor, spkcache_len: int,
                      cc: CompressionConfig, *, refresh: bool = False) -> tuple[Tensor, Tensor]:
    """Keep the `spkcache_len` most informative frames, grouped by speaker, each block ending in silence slots.

    emb_seq [B, n, D], preds [B, n, n_spk] (n > spkcache_len) -> ([B, spkcache_len, D], [B, spkcache_len, n_spk]).
    """
    batch, _, n_spk = preds.shape
    idx, disabled = select_spkcache(preds, spkcache_len, cc, refresh=refresh)
    d = emb_seq.shape[2]
    emb = torch.gather(emb_seq, 1, idx.unsqueeze(-1).expand(-1, -1, d))
    sil_emb = sil_emb.to(dtype=emb_seq.dtype, device=emb_seq.device).unsqueeze(0).expand(batch, -1)
    emb = torch.where(disabled.unsqueeze(-1), sil_emb.unsqueeze(1).expand(-1, spkcache_len, -1), emb)
    kept = torch.gather(preds, 1, idx.unsqueeze(-1).expand(-1, -1, n_spk))
    kept = torch.where(disabled.unsqueeze(-1), 0.0, kept)
    return emb, kept


def streaming_update(state: StreamingState, chunk: Tensor, preds: Tensor, lc: int, rc: int, sc: StreamingConfig,
                     cc: CompressionConfig, sil_emb: Tensor) -> StreamingState:
    """Append the chunk to the FIFO; move popped frames into the speaker cache and compress it when full.

    chunk [B, lc + L + rc, D]; preds [B, S + F + lc + L + rc, n_spk] at encoder rate.
    """
    s, f, n = state.spkcache.shape[1], state.fifo.shape[1], chunk.shape[1] - lc - rc
    fifo_preds = preds[:, s:s + f]
    chunk_preds = preds[:, s + f + lc:s + f + n + lc]
    fifo = torch.cat([state.fifo, chunk[:, lc:n + lc]], dim=1)
    fifo_preds = torch.cat([fifo_preds, chunk_preds], dim=1)
    spkcache, spkcache_preds, compressed = state.spkcache, state.spkcache_preds, state.compressed
    if f + n > sc.fifo_len:
        pop = min(max(sc.spkcache_update_period, n - sc.fifo_len + f), f + n)
        pop_embs, pop_preds = fifo[:, :pop], fifo_preds[:, :pop]
        fifo = fifo[:, pop:]
        spkcache = torch.cat([spkcache, pop_embs], dim=1)
        # Before the first compression the cache frames carry this step's predictions; afterwards they keep
        # the ones they were selected with.
        spkcache_preds = torch.cat([spkcache_preds if compressed else preds[:, :s], pop_preds], dim=1)
        if spkcache.shape[1] > sc.spkcache_len:
            # Only an already compressed state has a complete old cache prefix.
            spkcache, spkcache_preds = compress_spkcache(
                spkcache, spkcache_preds, sil_emb, sc.spkcache_len, cc, refresh=sc.refresh_cache and compressed
            )
            compressed = True
    return StreamingState(spkcache, fifo, spkcache_preds, compressed)


def stream_step(model: SortformerModel, state: StreamingState, chunk_feats: Tensor, lc: int, rc: int,
                sc: StreamingConfig, cc: CompressionConfig, seq_lengths: Tensor | None = None):
    """One streaming step: chunk_feats [B, (lc + L + rc) * 8, n_mels] -> (next state, this chunk's 10 ms
    probabilities [B, L * 8, n_spk])."""
    up = model.cfg.upsample
    emb = model.encoder.pre_encode(chunk_feats)
    s, f = state.spkcache.shape[1], state.fifo.shape[1]
    seq = torch.cat([state.spkcache, state.fifo, emb], dim=1)
    hr = model.head(model.encoder(seq, seq_lengths), seq_lengths)
    preds = downsample_preds(hr, up)
    if seq_lengths is not None:
        preds = preds * (torch.arange(preds.shape[1], device=preds.device)[None, :] < seq_lengths[:, None])[..., None]
    n = emb.shape[1] - lc - rc
    start = (s + f + lc) * up
    out = hr[:, start:start + n * up]
    state = streaming_update(state, emb, preds, lc, rc, sc, cc, model.head.learnable_sil_emb)
    return state, out


@torch.no_grad()
def stream_features(model: SortformerModel, feats: Tensor, lengths: Tensor, sc: StreamingConfig | None = None,
                    cc: CompressionConfig | None = None) -> Tensor:
    """feats [B, n_mels, T] (frames >= lengths ignored) -> speaker probabilities [B, T, n_spk] at 10 ms (the
    reference loop of nemotron-diar-trt, eager, including the last state update)."""
    sc, cc = sc or StreamingConfig(), cc or CompressionConfig()
    cfg = model.cfg
    factor = cfg.subsampling
    batch, _, n_frames = feats.shape
    state = StreamingState.empty(batch, cfg.d_model, feats.device)
    outs = []
    for stt, end, left, right in chunk_plan(n_frames, sc, factor):
        chunk_feats = feats[:, :, stt - left:end + right]
        lc, rc = round(left / factor), math.ceil(right / factor)
        seq_lengths = None  # batch 1: every position is valid
        if batch > 1:
            feat_len = (lengths - stt + left).clamp(0, chunk_feats.shape[2])
            seq_lengths = state.spkcache.shape[1] + state.fifo.shape[1] + (feat_len + factor - 1) // factor
        state, out = stream_step(model, state, chunk_feats.transpose(1, 2), lc, rc, sc, cc, seq_lengths)
        outs.append(out)
    total = torch.cat(outs, dim=1)[:, :n_frames]
    if batch > 1:
        total = total * (torch.arange(n_frames, device=total.device)[None, :] < lengths[:, None])[..., None]
    return total


@torch.no_grad()
def stream_probabilities(model: SortformerModel, waveform: Tensor, sc: StreamingConfig | None = None,
                         cc: CompressionConfig | None = None) -> Tensor:
    """One recording [N] at the model's sample rate (16 kHz) -> [T, n_spk] probabilities at 10 ms, T = the front
    end's frame count. Features in fp32, as Diarizer.pre_encoded computes them."""
    if waveform.dim() != 1:
        raise ValueError("stream_probabilities takes one mono recording [N]")
    with torch.autocast(device_type=waveform.device.type, enabled=False):
        wave = waveform.float()[None]
        features, seq_len = model.frontend(wave, torch.tensor([wave.shape[-1]], device=wave.device))
        features = features[:, :, :int(seq_len[0])]
        return stream_features(model, features, torch.tensor([features.shape[-1]], device=wave.device), sc, cc)[0]
