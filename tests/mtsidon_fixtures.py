"""Tiny MT-Sidon models, training batches, stand-in diarizer probabilities and the files a model is built from or
released with, for CPU tests (no downloads, no GPU, no real diarizer file)."""

import contextlib
import dataclasses
import io
import math
import tarfile
from pathlib import Path

import torch

from dialoguesidon2_fixtures import LATENT, tiny_config, tiny_hub, vae_cfg

SPEAKERS = 4  # tracks of a training mixture
SR = 24000
HOP = 480  # 24 kHz samples per 20-ms frame
TEN_MS = 240  # 24 kHz samples per diarizer probability frame
# NeMo's names of the three parts of the Sortformer, as a .nemo file stores them.
NEMO_PREFIXES = {"frontend.": "preprocessor.featurizer.", "encoder.": "encoder.", "head.": "sortformer_modules."}


# ---- the diarizer ----

def sortformer_shape(**overrides) -> dict:
    """A tiny Sortformer as a dict (model.cfg.diarizer.sortformer): the real front end's 10-ms frames at 16 kHz and
    80-ms encoder frames, four output channels. Every field can be written in a .nemo configuration."""
    from sidon.model.mtsidon.sortformer import SortformerConfig

    shape = dict(n_mels=16, d_model=16, n_heads=2, n_layers=2, ff_dim=32, hidden=8, n_spk=4)
    return dataclasses.asdict(SortformerConfig(**{**shape, **overrides}))


def tiny_sortformer(seed: int = 0, **overrides):
    """A random Sortformer in eval mode. Every parameter is drawn from N(0, 0.3^2) with its own generator (normalization
    weights and the silence embedding included, so that every tensor matters), and the front end holds NeMo's window
    and mel filter bank. The global random stream is left as it was."""
    from sidon.model.mtsidon.sortformer import SortformerConfig, SortformerModel, default_frontend

    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        model = SortformerModel(SortformerConfig(**sortformer_shape(**overrides)))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
        default_frontend(model.frontend)
    return model.eval()


def nemo_config(cfg) -> dict:
    """model_config.yaml of a .nemo file for a SortformerConfig: the settings SortformerConfig.from_nemo_yaml reads,
    in NeMo's layout and units (window sizes in seconds, the feed-forward width as an expansion factor)."""
    return {"sample_rate": cfg.sample_rate, "high_resolution": True, "streaming_mode": True,
            "preprocessor": {"sample_rate": cfg.sample_rate, "normalize": "NA", "window": "hann", "n_fft": cfg.n_fft,
                             "window_size": cfg.win_length / cfg.sample_rate,
                             "window_stride": cfg.hop_length / cfg.sample_rate, "features": cfg.n_mels},
            "encoder": {"subsampling": "feature_stacking", "self_attention_model": "rope", "d_model": cfg.d_model,
                        "n_heads": cfg.n_heads, "n_layers": cfg.n_layers, "ff_expansion": cfg.ff_dim / cfg.d_model,
                        "subsampling_factor": cfg.subsampling, "rope_base": cfg.rope_base,
                        "pos_emb_max_len": cfg.pos_max_len},
            "sortformer_modules": {"use_learnable_sil_emb": True, "tf_d_model": cfg.hidden, "num_spks": cfg.n_spk}}


def write_tar(path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Path(path)


def write_nemo(path, seed: int = 1, **overrides):
    """Write a .nemo file as sortformer.read_nemo reads it: a tar archive with model_config.yaml and
    model_weights.ckpt, the weights under NeMo's key names in bfloat16 (as the official file stores them), with two
    training-only heads that the loader drops. Returns the SortformerModel holding the file's weights in float32:
    what load_sortformer must give."""
    import yaml

    model = tiny_sortformer(seed, **overrides)
    rounded = {key: value.to(torch.bfloat16) for key, value in model.state_dict().items()}
    model.load_state_dict({key: value.to(torch.float32) for key, value in rounded.items()})
    stored = {}
    for key, value in rounded.items():
        prefix = next(p for p in NEMO_PREFIXES if key.startswith(p))
        stored[NEMO_PREFIXES[prefix] + key[len(prefix):]] = value
    stored["sortformer_modules.hidden_to_spks.weight"] = torch.ones(model.cfg.n_spk, 2 * model.cfg.hidden,
                                                                    dtype=torch.bfloat16)
    stored["sortformer_modules.activity_head.bias"] = torch.ones(1, dtype=torch.bfloat16)
    weights = io.BytesIO()
    torch.save(stored, weights)
    write_tar(path, {"model_config.yaml": yaml.safe_dump(nemo_config(model.cfg)).encode(),
                     "model_weights.ckpt": weights.getvalue()})
    return model


# ---- the model ----

def mtsidon_cfg(layers: int = 3, **kernels) -> dict:
    """The config of a tiny MT-Sidon built with initialize_pretrained=False: the shapes a built model records (vae,
    conditioner.hf_config, diarizer.sortformer) are given. kernels: overrides of the `kernels` section."""
    return {"vae": vae_cfg(), "sample_posterior": True,
            "conditioner": {"name": "facebook/w2v-bert-2.0", "layers": layers, "gradient_checkpointing": False,
                            "hf_config": tiny_config(num_hidden_layers=layers).to_dict()},
            "kernels": {"dropout": 0.5, "diarized_fraction": 0.0, "single_speaker_union": False, "max_speakers": 4,
                        **kernels},
            "diarizer": {"checkpoint": None, "sortformer": sortformer_shape()},
            "readout": {"hidden": 12}, "efficient_ssl_attention": True, "performance": {},
            "loss": {"assignment_weight": 1.0},
            "optim": {"fused": None, "lr": 1e-4, "conditioner_lr": 2e-5, "betas": [0.9, 0.95], "weight_decay": 0.0,
                      "warmup_steps": 2000, "cooldown_start": 160000, "min_lr_ratio": 0.0, "max_steps": 200000,
                      "max_grad_norm": 1.0, "skip_grad_norm": None},
            "vae_checkpoint": None, "statistics_path": None}


def set_statistics(model, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    model.vae.mean.copy_(0.1 * torch.randn(LATENT, generator=generator))
    model.vae.var.copy_(0.5 + torch.rand(LATENT, generator=generator))
    model.vae.stats_ready.fill_(True)


def amplify_decoder(vae, gain: float = 100.0) -> None:
    """Scale the first convolution of a random SSL-VAE decoder. As initialized, its output is a constant with a
    ripple of about a hundredth of it that depends on the latents, too little to tell two speakers' waveforms apart
    with confidence; with the gain the waveform follows the latents."""
    first = next(module for module in vae.decoder.modules() if isinstance(module, torch.nn.Conv1d))
    # The decoder's convolutions are weight-normalized: the gain goes to the magnitude, under either API.
    magnitude = first.weight_g if hasattr(first, "weight_g") else first.parametrizations.weight.original0
    with torch.no_grad():
        magnitude.mul_(gain)


def tiny_mtsidon(seed: int = 0, statistics: bool = True, **kernels):
    """A tiny random MT-Sidon in eval mode, with latent statistics and a decoder that follows its latents
    (amplify_decoder). kernels: overrides of model.cfg.kernels (diarized_fraction, single_speaker_union,
    max_speakers, dropout)."""
    from sidon.model.mtsidon.lightning_module import MTSidon

    torch.manual_seed(seed)
    model = MTSidon(mtsidon_cfg(**kernels), initialize_pretrained=False)
    if statistics:
        set_statistics(model, seed + 1)
    amplify_decoder(model.vae)
    return model.eval()


def write_stage_files(root: Path, seed: int = 0) -> dict:
    """The files a fresh MT-Sidon is built from, with tiny contents: the SSL-VAE stage checkpoint (the Lightning
    layout load_vae_checkpoint reads), the latent statistics of its encoder and the diarizer's .nemo file. Returns
    their paths (vae_checkpoint, statistics_path, diarizer) and the modules that hold the same weights (vae,
    sortformer)."""
    from sidon.model.dialoguesidon2.vae import SSLVAE

    root = Path(root)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        vae = SSLVAE(vae_cfg(), initialize_pretrained=False)
    files = {"vae_checkpoint": root / "vae.ckpt", "statistics_path": root / "statistics.pt",
             "diarizer": root / "diarizer.nemo", "vae": vae}
    torch.save({"hyper_parameters": {"cfg": {"vae": vae.cfg}},
                "state_dict": {f"vae.{key}": value for key, value in vae.state_dict().items()}},
               files["vae_checkpoint"])
    generator = torch.Generator().manual_seed(seed + 1)
    torch.save({"mean": 0.1 * torch.randn(LATENT, generator=generator),
                "var": 0.5 + torch.rand(LATENT, generator=generator), "count": 1000,
                "encoder_identity": vae.identity()}, files["statistics_path"])
    files["sortformer"] = write_nemo(files["diarizer"], seed + 1)
    return files


def fresh_mtsidon(files: dict, **kernels):
    """A tiny MT-Sidon built as for training (initialize_pretrained) from write_stage_files' files: the config holds
    the paths and none of the shapes, and the hub gives a tiny random w2v-BERT."""
    from sidon.model.mtsidon.lightning_module import MTSidon

    cfg = mtsidon_cfg(**kernels)
    del cfg["vae"], cfg["conditioner"]["hf_config"]
    cfg["diarizer"] = {"checkpoint": str(files["diarizer"])}
    cfg["vae_checkpoint"], cfg["statistics_path"] = str(files["vae_checkpoint"]), str(files["statistics_path"])
    with tiny_hub():
        return MTSidon(cfg)


def save_checkpoint(model, path, global_step: int = 0) -> Path:
    """A training checkpoint in the layout load_from_checkpoint reads: every weight, the diarizer's included."""
    import lightning

    torch.save({"state_dict": model.state_dict(), "hyper_parameters": {"cfg": model.cfg},
                "global_step": global_step, "pytorch-lightning_version": lightning.__version__}, path)
    return Path(path)


# ---- batches and diarizer outputs ----

def mixture_batch(seconds=(3.0, 2.4), speakers=(3, 2), seed: int = 0) -> dict:
    """A training batch as MTSidon.losses takes it: input_wav [B, 4, N] (zero padded), present and active [B, 4],
    noisy_mixture [B, N], input_wav_lens [B] at 24 kHz. The first speakers[i] tracks of mixture i are present, and
    each talks alone in its own share of the mixture (a tone of its own pitch with a little noise), so the tracks'
    activities differ; the mixture is their sum with noise."""
    generator = torch.Generator().manual_seed(seed)
    lengths = [int(round(s * SR / HOP)) * HOP for s in seconds]
    size = max(lengths)
    wav = torch.zeros(len(lengths), SPEAKERS, size)
    present = torch.zeros(len(lengths), SPEAKERS, dtype=torch.bool)
    for i, (n, count) in enumerate(zip(lengths, speakers)):
        present[i, :count] = True
        t = torch.arange(n) / SR
        for s in range(count):
            a, b = s * n // count, (s + 1) * n // count
            tone = 0.3 * torch.sin(2 * math.pi * (200 + 90 * s) * t[a:b])
            wav[i, s, a:b] = tone + 0.02 * torch.randn(b - a, generator=generator)
    mixture = wav.sum(1) + 0.01 * torch.randn(len(lengths), size, generator=generator)
    for i, n in enumerate(lengths):
        mixture[i, n:] = 0
    return {"input_wav": wav, "present": present, "active": present.clone(), "noisy_mixture": mixture,
            "input_wav_lens": torch.tensor(lengths), "sr": SR, "names": [f"example/{i}" for i in range(len(lengths))]}


def mixture_features(batch: dict) -> tuple[dict, torch.Tensor]:
    """The noisy mixtures' input features and their lengths at 24 kHz, as inference computes them."""
    from sidon.dialoguesidon2.audio import extract_features

    return extract_features(batch["noisy_mixture"], batch["input_wav_lens"], int(batch["sr"]))


def probabilities(frames: int, spans: dict, channels: int = 8, floor: float = 0.0) -> torch.Tensor:
    """Stand-in diarizer probabilities [frames, channels] at 10 ms: spans maps a channel to its runs (first frame, end
    frame, probability); every other entry is `floor`."""
    p = torch.full((frames, channels), floor)
    for channel, runs in spans.items():
        for start, end, value in runs:
            p[start:end, channel] = value
    return p


def pairs(p: torch.Tensor) -> torch.Tensor:
    """[t10, n] probabilities at 10 ms -> [n, t10 // 2] at the model's 20-ms frames: the mean of each pair."""
    return p[: p.size(0) // 2 * 2].reshape(p.size(0) // 2, 2, p.size(1)).mean(1).T


def background_of(activity: torch.Tensor, channel: int) -> torch.Tensor:
    """[n, t] channel activities -> [t]: the maximum over every channel but `channel`."""
    return torch.cat((activity[:channel], activity[channel + 1:])).amax(0)


@contextlib.contextmanager
def layerdrop_draws(model):
    """The global random numbers a model's w2v-BERT encoders take inside the block. The Hugging Face encoder draws
    one uniform number from the global CPU stream per layer and pass, in every mode (its LayerDrop); it yields a
    list that receives the layer count of every encoder pass, so its sum is the number of those draws."""
    from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertEncoder

    draws = []
    hooks = [module.register_forward_hook(lambda encoder, args, output: draws.append(len(encoder.layers)))
             for module in model.modules() if isinstance(module, Wav2Vec2BertEncoder)]
    try:
        yield draws
    finally:
        for hook in hooks:
            hook.remove()


def stream_after(state: torch.Tensor, draws: int) -> torch.Tensor:
    """The global CPU generator's state after `draws` single uniform draws from `state`. The current state is
    kept."""
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        for _ in range(draws):
            torch.rand([])
        return torch.get_rng_state()


def differ(a: torch.Tensor, b: torch.Tensor, share: float = 0.01) -> bool:
    """Whether two tensors differ somewhere by more than `share` of the first one's largest magnitude: the outputs
    of a random model have no known scale, so a difference is judged against it."""
    return float((a - b).abs().max()) > share * float(a.abs().max())
