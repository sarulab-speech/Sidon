"""Speaker kernels and the speaker activities that drive them.

The kernels are NVIDIA NeMo's multitalker speaker-kernel injection
(nemo/collections/asr/parts/mixins/multitalker_asr_mixins.py, Apache-2.0; self-speaker adaptation) applied to
w2v-BERT 2.0:

- a kernel is Linear(H, H) -> ReLU -> Dropout(0.5) -> Linear(H, H);
- at the input of encoder layer 1 (the output of the feature projection), with the target speaker's activity a and the
  other speakers' activity b (their union), both [R, T] in [0, 1]:
      x = x + K_spk(x * a);   x = x + K_bg(x * b)        (the second on the updated x)
- the encoder runs once per target speaker.

Activities are at the encoder's 20-ms frames. In training they are either an energy VAD of the clean target tracks
(oracle_activity; binary) or the frozen diarizer's probabilities of the mixture (soft), the target's channel found by
a Hungarian assignment (match_channels). At inference they are the diarizer's probabilities (detected_activity,
top_activity) or given by the caller.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SR = 24000
HOP = 480  # 24 kHz samples per encoder frame (20 ms)
MIN_SPEECH_S = 1.0  # a diarizer channel with this much speech above 0.5 is a detected speaker
MAX_SPEAKERS = 4  # speakers restored per window: the most active detected ones (training mixtures hold up to four)


def kernel(width: int, dropout: float) -> nn.Sequential:
    """NeMo's 'ff' speaker kernel with d_model = input size."""
    return nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width))


class SpeakerKernels(nn.Module):
    """The target kernel K_spk and the background kernel K_bg of the injection point."""

    def __init__(self, width: int, dropout: float = 0.5):
        super().__init__()
        self.target = kernel(width, dropout)
        self.background = kernel(width, dropout)

    def forward(self, x: Tensor, target: Tensor, background: Tensor) -> Tensor:
        """x [R, T, H], target and background activities [R, T] in [0, 1] -> [R, T, H]."""
        if target.shape != x.shape[:2] or background.shape != x.shape[:2]:
            raise ValueError("Activities must be [R, T] on the hidden states' frames")
        x = x + self.target(x * target[:, :, None].to(x.dtype))
        return x + self.background(x * background[:, :, None].to(x.dtype))


def union(activities: Tensor, dim: int) -> Tensor:
    """Several speakers' activities -> the activity of any of them: their maximum (zero for no speaker)."""
    return activities.amax(dim) if activities.size(dim) else activities.sum(dim)


def fit_frames(activity: Tensor, frames: int) -> Tensor:
    """[..., t] -> [..., frames]: cropped, or padded with its last value."""
    if activity.size(-1) >= frames:
        return activity[..., :frames]
    return torch.cat((activity, activity[..., -1:].expand(*activity.shape[:-1], frames - activity.size(-1))), -1)


def _dilate(mask: Tensor, radius: int) -> Tensor:
    if radius <= 0:
        return mask
    return F.max_pool1d(mask.float()[:, None], 2 * radius + 1, stride=1, padding=radius)[:, 0] > 0


def _runs_at_least(mask: Tensor, length: int) -> Tensor:
    """Keep only runs of True of at least `length` frames ([R, T] bool)."""
    if length <= 1:
        return mask
    if mask.size(1) < length:
        return torch.zeros_like(mask)
    # A frame belongs to a long run iff some window of `length` frames containing it is all True.
    full = F.avg_pool1d(mask.float()[:, None], length, stride=1)[:, 0] > 1 - 1e-6  # [R, T - length + 1]
    return _dilate_right(full, length - 1, mask.size(1))


def _dilate_right(starts: Tensor, extent: int, total: int) -> Tensor:
    """Frames t such that some window start s in [t - extent, t] is True."""
    padded = F.pad(starts.float()[:, None], (extent, total - starts.size(1)))
    return F.max_pool1d(padded, extent + 1, stride=1)[:, 0, :total] > 0


def oracle_activity(tracks: Tensor, frames: int, merge_s: float = 0.3, min_run_s: float = 0.15,
                    pad_s: float = 0.1) -> Tensor:
    """[B, S, N] clean 24 kHz targets -> [B, S, frames] float {0, 1}: each track's speech at the 20-ms frames, by a
    relative energy VAD (frames above max(p95 - 30 dB, -55 dBFS), gaps under merge_s closed, runs under min_run_s
    dropped, pad_s added on both sides)."""
    b, s, n = tracks.shape
    count = max(1, n // HOP)
    x = F.pad(tracks.float(), (0, max(0, count * HOP - n)))[..., :count * HOP].reshape(b * s, count, HOP)
    level = 10 * torch.log10(x.square().mean(-1) + 1e-12)
    threshold = torch.clamp(torch.quantile(level, 0.95, dim=1, keepdim=True) - 30.0, min=-55.0)
    active = level > threshold
    fps = SR / HOP
    # Closing by radius r (dilate, then erode) fills every gap of at most 2r frames: gaps shorter than merge_s.
    radius = (int(round(merge_s * fps)) - 1) // 2
    closed = ~_dilate(~_dilate(active, radius), radius)
    kept = _runs_at_least(closed, int(round(min_run_s * fps)))
    padded = _dilate(kept, int(round(pad_s * fps)))
    return fit_frames(padded.float().reshape(b, s, count), frames)


def at_frames(probabilities: Tensor) -> Tensor:
    """[B, t10, n_spk] diarizer probabilities at 10 ms -> [B, n_spk, t20], averaged in pairs to 20 ms."""
    b, t, n = probabilities.shape
    pairs = probabilities[:, :t // 2 * 2].reshape(b, t // 2, 2, n).mean(2) if t >= 2 else probabilities
    return pairs.transpose(1, 2)


def _onset(pairs: Tensor) -> Tensor:
    """[..., t20] -> [...]: the first frame above 0.5 (t20 for a channel that never is)."""
    return torch.where(pairs > 0.5, torch.arange(pairs.size(-1), device=pairs.device), pairs.size(-1)).amin(-1)


def top_activity(probabilities: Tensor, speakers: int, frames: int) -> tuple[Tensor, Tensor]:
    """A known speaker count: [B, t10, n_spk] diarizer probabilities -> (target [B, speakers, frames], background
    [B, speakers, frames]) at 20 ms for the `speakers` channels with the most activity, in order of their first
    frame above 0.5. A speaker's background is the maximum over every other channel, the unchosen ones included."""
    pairs = at_frames(probabilities)  # [B, n, t20]
    total = pairs.sum(-1)
    chosen = total.topk(min(speakers, pairs.size(1)), dim=1).indices  # [B, speakers]
    order = torch.gather(_onset(pairs), 1, chosen).argsort(1)
    chosen = torch.gather(chosen, 1, order)
    target = torch.gather(pairs, 1, chosen[:, :, None].expand(-1, -1, pairs.size(-1)))
    rest = torch.ones_like(total, dtype=torch.bool).scatter(1, chosen, False)
    others = union(pairs * rest[:, :, None], 1)
    count = target.size(1)
    background = []
    for k in range(count):
        other = [target[:, j] for j in range(count) if j != k] + [others]
        background.append(union(torch.stack(other), 0))
    return fit_frames(target, frames), fit_frames(torch.stack(background, 1), frames)


def detected_activity(probabilities: Tensor, frames: int, min_speech_s: float = MIN_SPEECH_S,
                      limit: int = MAX_SPEAKERS, return_channels: bool = False):
    """An unknown speaker count: [t10, n_spk] diarizer probabilities of one input -> (target [K, frames], background
    [K, frames], score [K]) at 20 ms for the K channels with at least min_speech_s of frames above 0.5 (the `limit`
    most active if more), in order of their first frame above 0.5. A speaker's background is the maximum over every
    other channel. score = min(1, seconds / (2 min_speech_s)), at least 0.5 exactly for a detected speaker.
    return_channels also returns the K channel ids (a long tensor) in the same order: with probabilities cut from a
    streaming pass over a whole recording they name the speakers across windows."""
    pairs = at_frames(probabilities[None])[0]  # [n, t20]
    seconds = (pairs > 0.5).sum(-1).float() * HOP / SR
    found = (seconds >= min_speech_s).nonzero().flatten()
    if found.numel() > limit:
        found = found[pairs[found].sum(-1).topk(limit).indices]
    found = found[_onset(pairs)[found].argsort()]
    target = pairs[found]
    others = []
    for k in found.tolist():
        rest = torch.cat((pairs[:k], pairs[k + 1:]))
        others.append(union(rest, 0) if rest.numel() else torch.zeros_like(pairs[k]))
    background = torch.stack(others) if others else pairs[:0]
    score = (seconds[found] / (2 * min_speech_s)).clamp(max=1.0)
    if return_channels:
        return fit_frames(target, frames), fit_frames(background, frames), score, found
    return fit_frames(target, frames), fit_frames(background, frames), score


def match_channels(reference: Tensor, probabilities: Tensor) -> list[int]:
    """Diarizer channels for the reference speakers: reference [S, T] activities and the diarizer's probabilities
    [n, T] -> for each reference speaker the channel of a one-to-one assignment maximizing the summed soft overlap
    sum_t min(reference, probability) (Hungarian); -1 for a speaker left without a channel (only when n < S)."""
    from scipy.optimize import linear_sum_assignment

    overlap = torch.minimum(reference[:, None, :].float(), probabilities[None].float()).sum(-1)  # [S, n]
    rows, columns = linear_sum_assignment(overlap.cpu().numpy(), maximize=True)
    channel = [-1] * reference.size(0)
    for r, c in zip(rows.tolist(), columns.tolist()):
        channel[r] = c
    return channel
