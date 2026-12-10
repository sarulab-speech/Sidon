"""The Sortformer speaker diarizer (NVIDIA Nemotron-3-Diarization) in plain PyTorch, and its loader.

The modules (SortformerConfig, MelFrontend to SortformerModel, convert_nemo_state_dict, read_nemo) are a copy of
nemotron-diar-trt 0.1.0 (https://github.com/Wataru-Nakata/nemotron-diar-trt, Apache-2.0;
src/nemotron_diar_trt/{config,modeling,checkpoint}.py), a port whose fp32 outputs match NVIDIA NeMo's. Kept: the mel
front end, the Transformer encoder and the speaker head; not copied: the streaming settings (sortformer_streaming.py
has the streaming loop), the export kernels and the download. The weights are NVIDIA's
(https://huggingface.co/nvidia/Nemotron-3-Diarization, file Nemotron-3-Diarization.nemo), under that model card's
licence; they are read from the .nemo file and are not part of this repository or of the MT-Sidon weights.
The copied modules are licensed under the Apache License 2.0 (LICENSES/Apache-2.0.txt). Changes from the original:
the three files are merged into this one and the parts listed above are left out; Diarizer, default_frontend and
build_diarizer below are this repository's.

Diarizer wraps the frozen model: a waveform at any sample rate -> the eight channels' speaker probabilities at 10 ms.
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch import Tensor


@dataclass(frozen=True)
class SortformerConfig:
    # frontend (NeMo FilterbankFeatures)
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 128
    preemph: float = 0.97
    log_zero_guard: float = 2**-24
    # encoder (TransformerEncoder: feature stacking, pre-norm blocks, RoPE)
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 31
    ff_dim: int = 2048
    subsampling: int = 8
    rope_base: float = 10000.0
    pos_max_len: int = 5000
    # head (SortformerModules)
    hidden: int = 192
    n_spk: int = 8
    upsample: int = 8  # high_resolution: one output frame per feature frame (10 ms)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def encoder_frame_seconds(self) -> float:
        return self.hop_length * self.subsampling / self.sample_rate

    @classmethod
    def from_nemo_yaml(cls, cfg: dict) -> SortformerConfig:
        pre, enc, sm = cfg["preprocessor"], cfg["encoder"], cfg["sortformer_modules"]
        sr = int(pre.get("sample_rate", cfg.get("sample_rate", 16000)))
        unsupported = {
            "preprocessor.normalize": (pre.get("normalize", "NA"), "NA"),
            "preprocessor.window": (pre.get("window", "hann"), "hann"),
            "preprocessor.frame_splicing": (pre.get("frame_splicing", 1), 1),
            "encoder.subsampling": (enc.get("subsampling"), "feature_stacking"),
            "encoder.self_attention_model": (enc.get("self_attention_model"), "rope"),
            "encoder.attn_mode": (enc.get("attn_mode", "full"), "full"),
            "encoder.xscaling": (enc.get("xscaling", False), False),
            "encoder.qkv_bias": (enc.get("qkv_bias", False), False),
            "encoder.qk_norm": (enc.get("qk_norm", False), False),
            "encoder.pre_block_norm": (enc.get("pre_block_norm", True), True),
            "encoder.feat_out": (enc.get("feat_out", -1), -1),
            "encoder.rotary_fraction": (enc.get("rotary_fraction", 1.0), 1.0),
            "sortformer_modules.use_learnable_sil_emb": (sm.get("use_learnable_sil_emb"), True),
            "high_resolution": (cfg.get("high_resolution", False), True),
            "output_subsampling_factor": (cfg.get("output_subsampling_factor", 1), 1),
            "streaming_mode": (cfg.get("streaming_mode", False), True),
            "transformer_encoder": (cfg.get("transformer_encoder"), None),
        }
        bad = {k: v for k, (v, want) in unsupported.items() if v != want}
        if bad:
            raise NotImplementedError(f"checkpoint settings this implementation does not cover: {bad}")
        return cls(
            sample_rate=sr,
            n_fft=int(pre.get("n_fft", 512)),
            win_length=int(round(float(pre.get("window_size", 0.025)) * sr)),
            hop_length=int(round(float(pre.get("window_stride", 0.01)) * sr)),
            n_mels=int(pre.get("features", 128)),
            d_model=int(enc["d_model"]),
            n_heads=int(enc["n_heads"]),
            n_layers=int(enc["n_layers"]),
            ff_dim=int(float(enc.get("ff_expansion", 4.0)) * int(enc["d_model"])),
            subsampling=int(enc["subsampling_factor"]),
            rope_base=float(enc.get("rope_base", 10000.0)),
            pos_max_len=int(enc.get("pos_emb_max_len", 5000)),
            hidden=int(sm["tf_d_model"]),
            n_spk=int(sm["num_spks"]),
            upsample=int(enc["subsampling_factor"]),
        )


class MelFrontend(nn.Module):
    """NeMo FilterbankFeatures at inference: pre-emphasis, centred STFT, power, mel, log; no normalization."""

    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.cfg = cfg
        # Both come from the checkpoint (bf16-rounded values), not from torch.hann_window / librosa.
        self.register_buffer("window", torch.zeros(cfg.win_length))
        self.register_buffer("fb", torch.zeros(1, cfg.n_mels, cfg.n_fft // 2 + 1))

    def seq_len(self, length: Tensor) -> Tensor:
        """Valid frames: the centred STFT's last frame is masked (NeMo get_seq_len)."""
        return torch.floor_divide(length + self.cfg.n_fft // 2 * 2 - self.cfg.n_fft, self.cfg.hop_length).long()

    def forward(self, x: Tensor, length: Tensor) -> tuple[Tensor, Tensor]:
        """x: [B, N] float32 waveform -> features [B, n_mels, N // hop + 1] (frames >= seq_len zeroed)."""
        cfg = self.cfg
        seq_len = self.seq_len(length)
        seq_len = torch.where(length == 0, torch.zeros_like(seq_len), seq_len)
        timemask = torch.arange(x.shape[1], device=x.device).unsqueeze(0) < length.unsqueeze(1)
        x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - cfg.preemph * x[:, :-1]), dim=1)
        x = x.masked_fill(~timemask, 0.0)
        x = torch.stft(x, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, center=True,
                       window=self.window.to(dtype=torch.float, device=x.device), return_complex=True,
                       pad_mode="constant")
        x = torch.view_as_real(x)
        x = torch.sqrt(x.pow(2).sum(-1))
        x = x.pow(2.0)
        x = torch.matmul(self.fb.to(x.dtype), x)
        x = torch.log(x + cfg.log_zero_guard)
        mask = torch.arange(x.size(-1), device=x.device).repeat(x.size(0), 1) >= seq_len.unsqueeze(1)
        x = x.masked_fill(mask.unsqueeze(1), 0.0)
        return x, seq_len


class FeatureStacking(nn.Module):
    """Stack `subsampling` consecutive feature frames (zero-padded at the end) and project them."""

    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.factor = cfg.subsampling
        self.proj = nn.Linear(cfg.subsampling * cfg.n_mels, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, n_mels] -> [B, ceil(T / factor), d_model]."""
        b, t, c = x.shape
        pad = (self.factor - t % self.factor) % self.factor
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return self.proj(x.reshape(b, (t + pad) // self.factor, c * self.factor))


def rope_tables(cfg: SortformerConfig) -> tuple[Tensor, Tensor]:
    """cos/sin for positions 0..pos_max_len-1, computed on the CPU in fp32 exactly like NeMo."""
    d = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, d, 2, dtype=torch.float32, device="cpu") / d))
    positions = torch.arange(0, cfg.pos_max_len, dtype=torch.float32, device="cpu")
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.n_heads, self.head_dim, self.d_model = cfg.n_heads, cfg.head_dim, cfg.d_model
        self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x, cos, sin, key_mask=None):
        """x [B, T, D]; cos/sin [T, head_dim]; key_mask [B, T] bool (True = valid) or None (all valid)."""
        b, t, _ = x.shape
        qkv = self.w_qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        cos, sin = cos.to(q.dtype).view(1, 1, t, self.head_dim), sin.to(q.dtype).view(1, 1, t, self.head_dim)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cfg.d_model, cfg.ff_dim), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(cfg.ff_dim, cfg.d_model))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x, cos, sin, key_mask=None):
        x = x + self.attn(self.norm1(x), cos, sin, key_mask)
        return x + self.ffn(self.norm2(x))


class Encoder(nn.Module):
    """TransformerEncoder; `forward` takes pre-encoded embeddings (NeMo's bypass_pre_encode=True path)."""

    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.pre_encode = FeatureStacking(cfg)
        self.embed_norm = nn.LayerNorm(cfg.d_model)
        self.layers = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = nn.LayerNorm(cfg.d_model)
        cos, sin = rope_tables(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def hidden_states(self, x: Tensor, lengths: Tensor | None = None) -> list[Tensor]:
        """x [B, T, D] pre-encoded -> the normalized embedding, each block's output and, last, the final-norm
        output the head reads: n_layers + 1 tensors [B, T, D]. lengths masks padded keys (None: all valid)."""
        t = x.shape[1]
        cos, sin = self.rope_cos[:t].to(x.dtype), self.rope_sin[:t].to(x.dtype)
        key_mask = None if lengths is None else torch.arange(t, device=x.device)[None, :] < lengths[:, None]
        x = self.embed_norm(x)
        states = [x]
        for layer in self.layers:
            x = layer(x, cos, sin, key_mask)
            states.append(x)
        states[-1] = self.final_norm(x)
        return states

    def forward(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        return self.hidden_states(x, lengths)[-1]


class SortformerHead(nn.Module):
    """SortformerModules at inference: projection, subpixel upsampling to 10 ms, two-layer speaker MLP."""

    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.upsample = cfg.upsample
        self.encoder_proj = nn.Linear(cfg.d_model, cfg.hidden)
        self.subpixel_upsample = nn.Conv1d(cfg.hidden, cfg.hidden * cfg.upsample, kernel_size=3, padding=1)
        self.first_hidden_to_hidden = nn.Linear(cfg.hidden, cfg.hidden)
        self.single_hidden_to_spks = nn.Linear(cfg.hidden, cfg.n_spk)
        self.learnable_sil_emb = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, enc: Tensor, lengths: Tensor | None = None) -> Tensor:
        """enc [B, T, D] -> speaker probabilities [B, T * upsample, n_spk] (zero beyond lengths * upsample)."""
        h = self.encoder_proj(enc)
        b, t, c = h.shape
        if lengths is not None:
            h = h * (torch.arange(t, device=enc.device)[None, :] < lengths[:, None]).unsqueeze(-1).to(h.dtype)
        h = self.subpixel_upsample(h.transpose(1, 2)).transpose(1, 2)
        h = h.reshape(b, t, self.upsample, c).reshape(b, t * self.upsample, c)
        h = self.first_hidden_to_hidden(F.relu(h))
        logits = self.single_hidden_to_spks(F.relu(h))
        preds = torch.sigmoid(logits)
        if lengths is not None:
            mask = torch.arange(t, device=enc.device)[None, :] < lengths[:, None]
            preds = preds * mask.repeat_interleave(self.upsample, dim=1).unsqueeze(-1)
        return preds


class SortformerModel(nn.Module):
    def __init__(self, cfg: SortformerConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = MelFrontend(cfg)
        self.encoder = Encoder(cfg)
        self.head = SortformerHead(cfg)


# NeMo prefixes -> ours; training-only heads that never feed the probabilities are dropped.
RENAMES = {"preprocessor.featurizer.": "frontend.", "encoder.": "encoder.", "sortformer_modules.": "head."}
UNUSED = ("sortformer_modules.hidden_to_spks.", "sortformer_modules.activity_head.")


def convert_nemo_state_dict(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    out = {}
    for key, value in sd.items():
        if key.startswith(UNUSED):
            continue
        for old, new in RENAMES.items():
            if key.startswith(old):
                out[new + key[len(old):]] = value
                break
        else:
            raise KeyError(f"unexpected checkpoint key {key}")
    return out


def _member(tar: tarfile.TarFile, name: str) -> bytes:
    for m in tar.getmembers():
        if m.isfile() and Path(m.name).name == name:
            return tar.extractfile(m).read()
    raise FileNotFoundError(f"{name} not in {tar.name}")


def read_nemo(path: str | Path) -> tuple[dict, dict[str, Tensor]]:
    """(model_config.yaml as a dict, NeMo state dict as stored: bf16 tensors)."""
    with tarfile.open(path, "r:*") as tar:
        cfg = yaml.safe_load(_member(tar, "model_config.yaml"))
        sd = torch.load(io.BytesIO(_member(tar, "model_weights.ckpt")), map_location="cpu", weights_only=True)
    return cfg, sd


def load_sortformer(path: str | Path) -> SortformerModel:
    """The official .nemo in fp32 (NeMo also runs the bf16-stored weights in fp32), frozen, in eval mode."""
    raw_cfg, sd = read_nemo(path)
    model = SortformerModel(SortformerConfig.from_nemo_yaml(raw_cfg))
    model.load_state_dict({k: v.to(torch.float32) for k, v in convert_nemo_state_dict(sd).items()}, strict=True)
    return model.eval().requires_grad_(False)


class Diarizer(nn.Module):
    """The frozen Sortformer as MT-Sidon uses it: speaker probabilities of a mixture, offline (one pass over the
    whole input, as in training and for inputs of at most one window) or streaming (any length)."""

    def __init__(self, sortformer: SortformerModel):
        super().__init__()
        self.sortformer = sortformer.eval().requires_grad_(False)
        self._resamplers = {}

    def resample(self, waveform: Tensor, sample_rate: int) -> Tensor:
        target = self.sortformer.cfg.sample_rate
        if sample_rate == target:
            return waveform
        key = (sample_rate, waveform.device)
        if key not in self._resamplers:
            import torchaudio

            self._resamplers[key] = torchaudio.transforms.Resample(sample_rate, target).to(waveform.device)
        return self._resamplers[key](waveform)

    @torch.no_grad()
    def pre_encoded(self, waveform: Tensor, sample_rate: int) -> Tensor:
        """Equal-length rows [b, N] at sample_rate -> the encoder's input [b, t, d_model] (features in fp32)."""
        model = self.sortformer
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            wave = self.resample(waveform.float(), sample_rate)
            lengths = torch.full((wave.size(0),), wave.size(-1), device=wave.device)
            features, seq_len = model.frontend(wave, lengths)
            features = features[:, :, :int(seq_len[0])].transpose(1, 2)
        return model.encoder.pre_encode(features)

    @torch.no_grad()
    def speaker_probabilities(self, waveform: Tensor, sample_rate: int) -> Tensor:
        """Equal-length rows [b, N] -> the model's own output [b, t * upsample, n_spk] at 10 ms."""
        return self.sortformer.head(self.sortformer.encoder(self.pre_encoded(waveform, sample_rate)))

    def train(self, mode: bool = True):
        super().train(mode)
        self.sortformer.eval()
        return self


def default_frontend(frontend: MelFrontend) -> None:
    """NeMo's window and slaney mel filterbank, computed here (a checkpoint stores bf16-rounded copies)."""
    import torchaudio

    cfg = frontend.cfg
    frontend.window.copy_(torch.hann_window(cfg.win_length, periodic=False))
    fb = torchaudio.functional.melscale_fbanks(cfg.n_fft // 2 + 1, 0.0, cfg.sample_rate / 2, cfg.n_mels,
                                               cfg.sample_rate, norm="slaney", mel_scale="slaney")
    frontend.fb.copy_(fb.T.unsqueeze(0))



def build_diarizer(checkpoint: str | Path | None, shape: dict | None = None) -> Diarizer:
    """checkpoint: the .nemo file, read for its weights. Without it the model is built from `shape` (a
    SortformerConfig as a dict) with seeded random weights and the default front end: a saved MT-Sidon model takes
    the weights from its state_dict or from the .nemo file afterwards. The global RNG is left as it was."""
    with torch.random.fork_rng(devices=[]):
        if checkpoint:
            return Diarizer(load_sortformer(checkpoint))
        torch.default_generator.manual_seed(0)
        sortformer = SortformerModel(SortformerConfig(**shape))
        with torch.no_grad():
            default_frontend(sortformer.frontend)
        return Diarizer(sortformer)
