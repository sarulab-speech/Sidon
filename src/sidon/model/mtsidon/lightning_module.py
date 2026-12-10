"""The MT-Sidon Lightning module: speech restoration and speaker-activity-guided extraction of one speaker per
forward pass."""

from copy import deepcopy

import torch
from lightning import LightningModule
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from sidon.model.dialoguesidon2.functional import finite_or_raise, length_mask, masked_mse
from sidon.model.dialoguesidon2.lightning_module import (UNSET, as_dict, learning_rate_factor, optimizer_groups,
                                                         reseed_training, safe_gradients, set_conditioner_finetune)
from sidon.model.dialoguesidon2.performance import adamw, compile_training_blocks
from sidon.model.dialoguesidon2.readout import ReadoutHead
from sidon.model.dialoguesidon2.ssl_attention import optimize_relative_key_attention
from sidon.model.dialoguesidon2.vae import SSLVAE, load_vae_checkpoint, stable_seed

from .sortformer import build_diarizer
from .speaker_kernel import (MAX_SPEAKERS, SpeakerKernels, at_frames, detected_activity, fit_frames, match_channels,
                             oracle_activity, top_activity, union)

__all__ = ["MTSidon"]

KERNEL_SEED = 19  # the kernels' initialization draws from their own stream, whatever was built before them
SSL_ATTENTION = ("relative_key", "w2vbert_fast")


def optimize_attention(model: nn.Module, backend: str = "relative_key") -> None:
    """Faster w2v-BERT 2.0 attention inside `model`, in place, with unchanged parameter names and the same
    mathematics as the Hugging Face layers.

    relative_key (default): this repository's RelativeKeyAttention, with no extra dependency.
    w2vbert_fast: the w2v-bert-fast package (https://github.com/Wataru-Nakata/w2v-bert-fast, Apache-2.0; fused
    Triton kernels, CUDA only). The released MT-Sidon was trained and evaluated with it; the two backends differ
    by floating-point rounding (waveforms agreed to 36 to 62 dB on test recordings)."""
    if backend not in SSL_ATTENTION:
        raise ValueError(f"ssl_attention must be one of {SSL_ATTENTION}, not {backend!r}")
    if backend == "relative_key":
        optimize_relative_key_attention(model)
        return
    from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertEncoder

    import w2vbert_fast

    for module in [m for m in model.modules() if isinstance(m, Wav2Vec2BertEncoder)]:
        w2vbert_fast.optimize(module)


class MTSidon(LightningModule):
    """The noisy mixture's input features go through the feature projection of a fully fine-tuned w2v-BERT 2.0; the
    speaker kernels then inject the target speaker's activity and the other speakers' activity, and the encoder
    layers and a per-frame readout head predict the target speaker's standardized SSL-VAE latents. Training
    minimizes the MSE against the latents of the clean target track (posterior draws of the frozen SSL-VAE,
    standardized with the latent statistics), one target speaker per mixture. Inference runs one pass per speaker,
    de-normalizes the prediction and decodes it with the SSL-VAE decoder: no sampling.

    The activities come from a frozen Sortformer diarizer (eight channels of speaker probabilities). In training a
    share of the mixtures (kernels.diarized_fraction) takes the diarizer's probabilities of the mixture, the target's
    channel found by a Hungarian assignment against the reference activities; the others take an energy VAD of the
    clean tracks.

    cfg (config/model/mtsidon.yaml): vae_checkpoint and statistics_path (the SSL-VAE stage outputs) and
    diarizer.checkpoint (the .nemo file), read when initialize_pretrained; conditioner {name, layers,
    gradient_checkpointing}, kernels {dropout, diarized_fraction, single_speaker_union, max_speakers}, readout
    {hidden}, sample_posterior, efficient_ssl_attention, ssl_attention (optimize_attention), performance, loss
    {assignment_weight}, optim. Building with
    initialize_pretrained records the VAE, conditioner and diarizer shapes in cfg, so a checkpoint or release
    rebuilds without the hub or the files.
    """

    GRADIENT_GROUPS = (("conditioner", "conditioner."), ("kernels", "kernels."), ("readout", "readout."))

    def __init__(self, cfg, initialize_pretrained: bool = True):
        super().__init__()
        import dataclasses

        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

        self.cfg = as_dict(cfg)
        conditioner_cfg = self.cfg.setdefault("conditioner", {})
        kernel_cfg = self.cfg.setdefault("kernels", {})
        diarizer_cfg = self.cfg.setdefault("diarizer", {})
        if initialize_pretrained:
            for key in ("vae_checkpoint", "statistics_path"):
                if self.cfg.get(key) in UNSET:
                    raise ValueError(f"Set model.cfg.{key} (the SSL-VAE stage outputs) to train MT-Sidon")
            if diarizer_cfg.get("checkpoint") in UNSET:
                raise ValueError("Set model.cfg.diarizer.checkpoint (Nemotron-3-Diarization.nemo) to train MT-Sidon")
            vae_cfg, vae_state = load_vae_checkpoint(self.cfg["vae_checkpoint"])
            self.vae = SSLVAE(vae_cfg, initialize_pretrained=False)
            self.vae.load_weights(vae_state)
            self.vae.load_statistics(self.cfg["statistics_path"])
            self.cfg["vae"] = self.vae.cfg
            layers = conditioner_cfg.get("layers")
            depth = {} if layers is None else {"num_hidden_layers": int(layers)}
            base = Wav2Vec2BertModel.from_pretrained(conditioner_cfg.get("name", "facebook/w2v-bert-2.0"),
                                                     layerdrop=0.0, apply_spec_augment=False, **depth)
            conditioner_cfg["hf_config"] = base.config.to_dict()
        else:
            self.vae = SSLVAE(self.cfg["vae"], initialize_pretrained=False)
            base = Wav2Vec2BertModel(Wav2Vec2BertConfig.from_dict(deepcopy(conditioner_cfg["hf_config"])))
        self.vae.sample_posterior = bool(self.cfg.get("sample_posterior", True))
        self.vae.requires_grad_(False).eval()
        if self.cfg.get("efficient_ssl_attention", True):
            backend = self.cfg.get("ssl_attention", "relative_key")
            optimize_attention(self.vae, backend)
            optimize_attention(base, backend)
        self.conditioner = base
        if getattr(base, "intermediate_ffn", None) is not None or getattr(base, "adapter", None) is not None:
            raise ValueError("Speaker kernels expect a conditioner without intermediate FFN or adapter")
        set_conditioner_finetune(self.conditioner)
        if conditioner_cfg.get("gradient_checkpointing", False):
            self.conditioner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Models loaded with from_pretrained start in eval mode.
        self.conditioner.train(self.training)
        self.readout = ReadoutHead(base.config.hidden_size, int(self.cfg.get("readout", {}).get("hidden", 1280)),
                                   self.vae.dim, speakers=1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(KERNEL_SEED)
            self.kernels = SpeakerKernels(base.config.hidden_size, float(kernel_cfg.get("dropout", 0.5)))
        self.diarizer = build_diarizer(diarizer_cfg.get("checkpoint") if initialize_pretrained else None,
                                       diarizer_cfg.get("sortformer"))
        diarizer_cfg["sortformer"] = dataclasses.asdict(self.diarizer.sortformer.cfg)
        self.save_hyperparameters({"cfg": self.cfg}, logger=False)

    @property
    def max_speakers(self) -> int:
        """Speakers restored per window when the count is unknown: the most active detected ones."""
        return int(self.cfg.get("kernels", {}).get("max_speakers", MAX_SPEAKERS))

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        self.diarizer.eval()
        return self

    def on_fit_start(self):
        torch.set_float32_matmul_precision("medium")
        compile_training_blocks(self)

    def on_train_start(self):
        # Rank and start step separate the posterior, activity and dropout draws.
        reseed_training(self)

    # ---- the conditioner with speaker kernels ----

    def encode_targeted(self, inputs: dict[str, Tensor], target: Tensor, background: Tensor
                        ) -> tuple[Tensor, Tensor]:
        """The conditioner run once per target speaker. inputs: the mixture's input features (padded, with a
        contiguous attention mask); target and background [B, K, T'] activities at the encoder's frames, T' at
        least every row's frame count. Returns [B, K, T, C] and the [B] frame counts. Every row is cut to its
        frames before the kernels and the encoder, so no padded frame reaches them."""
        model = self.conditioner
        features = inputs["input_features"]
        masks = inputs["attention_mask"].bool()
        lengths = masks.sum(1)
        if not torch.equal(masks, length_mask(lengths, features.size(1))):
            raise ValueError("SSL masks must be contiguous valid prefixes")
        b, k = features.size(0), target.size(1)
        outputs = [None] * b
        for length in lengths.unique().tolist():
            index = (lengths == length).nonzero().flatten()
            x = features[index, :length]
            finite_or_raise(x, "SSL input")
            hidden, _ = model.feature_projection(x)
            # As Wav2Vec2BertModel.forward: time masking (training only, if configured) before encoder layer 1.
            hidden = model._mask_hidden_states(hidden, attention_mask=None)
            frames = hidden.size(1)
            rows = hidden[:, None].expand(-1, k, -1, -1).flatten(0, 1)  # [n*K, frames, C]
            rows = self.kernels(rows, fit_frames(target[index].to(hidden.device), frames).flatten(0, 1),
                                fit_frames(background[index].to(hidden.device), frames).flatten(0, 1))
            out = model.encoder(rows, attention_mask=None)[0]  # [n*K, frames, C]
            finite_or_raise(out, "SSL representation")
            for i, value in zip(index.tolist(), out.unflatten(0, (len(index), k)).transpose(0, 1).unbind(1)):
                outputs[i] = value.transpose(0, 1)  # [frames, K, C]
        sizes = torch.tensor([x.size(0) for x in outputs], device=features.device)
        return pad_sequence(outputs, batch_first=True).transpose(1, 2), sizes

    # ---- training ----

    def target_batch(self, batch: dict, generator: torch.Generator | None = None
                     ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """One target speaker per mixture, drawn uniformly among the speakers with at least a second of speech
        (`active`), else among the present ones. batch: input_wav [B, S, N] clean tracks with present [B, S].
        Returns the target's standardized latent [B, T, D], the [B] frame counts, the kernels' activities target
        and background [B, 1, T'] and the statistics of the diarized draw (empty outside training)."""
        from sidon.dialoguesidon2.audio import extract_features

        wav, lengths, present = batch["input_wav"], batch["input_wav_lens"], batch["present"]
        if wav.ndim != 3 or present.shape != wav.shape[:2]:
            raise ValueError("Expected input_wav [B, S, N] and present [B, S]")
        if int(batch["sr"]) != 24000:
            raise ValueError("Speaker activities expect 24 kHz tracks")
        device = self.device
        present = present.to(device).bool()
        eligible = batch.get("active", present).to(device).bool() & present
        eligible = torch.where(eligible.any(1, keepdim=True), eligible, present)
        if not bool(eligible.any(1).all()):
            raise ValueError("Every mixture needs a present speaker")
        # One uniform draw per mixture (the validation generator makes it repeatable).
        u = torch.rand(wav.size(0), device=device if generator is None else generator.device, generator=generator)
        counts = eligible.sum(1)
        pick = (u.to(device) * counts).long().clamp(max=counts - 1)  # the pick-th eligible row
        choice = (eligible.long().cumsum(1) == (pick + 1)[:, None]) & eligible
        index = choice.float().argmax(1)  # [B]
        wav = wav.to(device)
        rows = wav[torch.arange(wav.size(0), device=device), index]  # [B, N]
        inputs, _ = extract_features(rows, lengths.to(device), int(batch["sr"]))
        z, frames = self.vae.encode(inputs)  # [B, T, D]
        activity = oracle_activity(wav, batch["noisy_mixture_ssl_inputs"]["input_features"].size(1))  # [B, S, T']
        activity = activity * present[:, :, None]
        where = index[:, None, None].expand(-1, 1, activity.size(-1))
        target = activity.gather(1, where)
        background = union(activity.scatter(1, where, 0.0), 1)[:, None]
        stats = {}
        fraction = float(self.cfg.get("kernels", {}).get("diarized_fraction", 0.0))
        if self.training and fraction > 0:
            target, background, stats = self.diarized_activities(batch, activity, present, index, target,
                                                                 background, fraction)
        return z, frames, target, background, stats

    @torch.no_grad()
    def diarized_activities(self, batch: dict, activity: Tensor, present: Tensor, index: Tensor, target: Tensor,
                            background: Tensor, fraction: float) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Each mixture, with probability `fraction`, takes the frozen diarizer's probabilities of its noisy mixture
        in place of the reference activities: the target's channel is its one in a Hungarian assignment of channels
        to the present reference speakers, and the background is the maximum over every other channel, as at
        inference. The single-speaker union rule: for a mixture with one present speaker every channel is that
        speaker's (the target is the maximum over all channels and the background is zero), so that speech the
        diarizer splits off to another channel is not presented as background. target and background [B, 1, T'] are
        replaced in the chosen rows. Returns them with the chosen share and, over the chosen rows, the frame
        agreement of the target's activity (above 0.5) with its reference."""
        device, frames = target.device, target.size(-1)
        chosen = (torch.rand(target.size(0), device=device) < fraction).nonzero().flatten().tolist()
        target, background = target.clone(), background.clone()
        waveform, lengths, rate = batch["noisy_mixture"], batch["input_wav_lens"], int(batch["sr"])
        # One diarizer call per group of equal-length mixtures.
        probabilities = {}
        for size in sorted({int(lengths[i]) for i in chosen}):
            group = [i for i in chosen if int(lengths[i]) == size]
            probs = self.diarizer.speaker_probabilities(waveform[group, :size].to(device), rate)
            for i, row in zip(group, at_frames(probs.float())):
                probabilities[i] = fit_frames(row, frames)  # [n, T']
        single_union = bool(self.cfg.get("kernels", {}).get("single_speaker_union", False))
        agreement, unions = [], 0
        for i in chosen:
            channels = probabilities[i]
            rows = present[i].nonzero().flatten()
            if single_union and rows.numel() == 1:
                target[i, 0] = channels.amax(0)
                background[i, 0] = torch.zeros_like(target[i, 0])
                agreement.append(((target[i, 0] > 0.5) == (activity[i, index[i]] > 0.5)).float().mean())
                unions += 1
                continue
            channel = match_channels(activity[i, rows], channels)[int((rows == index[i]).nonzero())]
            if channel < 0:  # fewer channels than speakers: keep the reference activities
                continue
            target[i, 0] = channels[channel]
            background[i, 0] = union(torch.cat((channels[:channel], channels[channel + 1:])), 0) \
                if channels.size(0) > 1 else torch.zeros_like(channels[channel])
            agreement.append(((channels[channel] > 0.5) == (activity[i, index[i]] > 0.5)).float().mean())
        stats = {"diarized_share": torch.tensor(len(chosen) / target.size(0), device=device)}
        if single_union:
            stats["single_union_share"] = torch.tensor(unions / max(len(chosen), 1), device=device)
        if agreement:
            stats["diarized_agreement"] = torch.stack(agreement).mean()
        return target, background, stats

    def losses(self, batch: dict, generator: torch.Generator | None = None) -> tuple[dict[str, Tensor], int]:
        """The training losses of a batch (input_wav [B, S, N], present [B, S], optionally active [B, S],
        noisy_mixture [B, N], input_wav_lens [B], sr) and its number of examples."""
        from sidon.dialoguesidon2.audio import extract_features

        batch = dict(batch)
        if "noisy_mixture_ssl_inputs" not in batch:
            batch["noisy_mixture_ssl_inputs"], _ = extract_features(
                batch["noisy_mixture"].to(self.device), batch["input_wav_lens"].to(self.device), int(batch["sr"]))
        target, lengths, activity, background, stats = self.target_batch(batch, generator)
        condition, condition_lengths = self.encode_targeted(batch["noisy_mixture_ssl_inputs"], activity, background)
        if not torch.equal(lengths, condition_lengths):
            raise ValueError("Mixture and target SSL lengths differ")
        mask = length_mask(lengths, target.size(1))
        target = target[:, None].masked_fill(~mask[:, None, :, None], 0)  # [B, 1, T, D]
        prediction = self.readout(condition[:, 0].masked_fill(~mask[:, :, None], 0))  # [B, T, D]
        assignment = masked_mse(prediction[:, None], target, mask).mean()
        losses = {"loss": float(self.cfg.get("loss", {}).get("assignment_weight", 1.0)) * assignment,
                  "assignment": assignment}
        finite_or_raise(losses["loss"], "readout loss")
        losses.update(stats)
        return losses, target.size(0)

    def step(self, batch: dict, stage: str, generator: torch.Generator | None = None) -> Tensor:
        losses, count = self.losses(batch, generator)
        for name, value in losses.items():
            self.log(f"{stage}/{name}", value, sync_dist=stage != "train", batch_size=count)
        return losses["loss"]

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        # The target draw and the posterior draws are seeded per (rank, batch), so validation passes are comparable
        # and take none of this module's draws from the training stream. Validation uses the reference activities.
        generator = torch.Generator(device=self.device).manual_seed(stable_seed("val", self.global_rank, batch_idx))
        with self.vae.posterior_draws("val_posterior", self.global_rank, batch_idx):
            return self.step(batch, "val", generator)

    def log_gradient_groups(self):
        groups = {}
        for name, parameter in self.named_parameters():
            if parameter.grad is not None:
                group = next((g for g, prefix in self.GRADIENT_GROUPS if name.startswith(prefix)), "other")
                groups.setdefault(group, []).append(parameter.grad)
        for group, grads in groups.items():
            self.log(f"train/grad_norm_{group}", torch.nn.utils.get_total_norm(grads))

    def on_before_optimizer_step(self, optimizer):
        # Per-module norms only on steps that are written to the loggers.
        connector = getattr(self.trainer, "_logger_connector", None)
        if connector is None or connector.should_update_logs:
            self.log_gradient_groups()
        options = self.cfg["optim"]
        valid, norm = safe_gradients(self, max_norm=float(options.get("max_grad_norm", 1.0)),
                                     max_abs_norm=options.get("skip_grad_norm", 20.0))
        self.log("train/update_skipped", float(not valid))
        self.log("train/grad_norm", torch.nan_to_num(norm, nan=0, posinf=1e20))

    def configure_optimizers(self):
        cfg = self.cfg["optim"]
        parameters = optimizer_groups(self, self.conditioner, cfg.get("conditioner_lr"))
        optimizer = adamw(parameters, fused=cfg.get("fused"), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                          betas=tuple(cfg.get("betas", (0.9, 0.999))))
        warmup, cooldown = int(cfg["warmup_steps"]), cfg.get("cooldown_start")
        max_steps, floor = int(cfg["max_steps"]), float(cfg.get("min_lr_ratio", 0.0))

        def schedule(step):
            return learning_rate_factor(step, warmup, cooldown, max_steps, floor)

        return {"optimizer": optimizer, "lr_scheduler": {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule), "interval": "step",
            "name": "train/lr"}}

    # ---- inference ----

    def _check_inference(self, waveform_lengths: Tensor) -> None:
        if self.training:
            raise RuntimeError("Call eval() before inference")
        if (waveform_lengths <= 0).any() or (waveform_lengths > 120 * 24000).any():
            raise ValueError("Input duration must be in (0, 120] seconds; longer inputs go through "
                             "sidon.mtsidon.infer")

    @torch.no_grad()
    def predict_latents(self, inputs: dict[str, Tensor], target: Tensor, background: Tensor
                        ) -> tuple[Tensor, Tensor]:
        """Activities [B, K, T'] with K >= 1 -> the K speakers' standardized latents [B, K, T, D] (zero on padded
        frames) and the [B] frame counts: one conditioner pass per speaker."""
        condition, lengths = self.encode_targeted(inputs, target, background)  # [B, K, T, C]
        mask = length_mask(lengths, condition.size(2))
        b, k = condition.shape[:2]
        latent = self.readout.predict(condition.flatten(0, 1), mask.repeat_interleave(k, 0))
        return latent.unflatten(0, (b, k)), lengths

    @torch.no_grad()
    def restore(self, inputs: dict[str, Tensor], waveform_lengths: Tensor, target: Tensor, background: Tensor
                ) -> Tensor:
        """Given activities: mixture features and target / background [B, K, T'] -> waveforms [B, K, N] at 24 kHz,
        speaker k of each mixture restored with its own activities."""
        self._check_inference(waveform_lengths)
        b, k = target.shape[:2]
        if k == 0:
            return torch.zeros(b, 0, int(waveform_lengths.max()), device=self.device)
        latent, lengths = self.predict_latents(inputs, target, background)
        return self.vae.decode(latent, lengths, waveform_lengths)

    @torch.no_grad()
    def separate_detected(self, inputs: dict[str, Tensor], waveform_lengths: Tensor,
                          mixture: tuple[Tensor, Tensor, int]) -> tuple[Tensor, Tensor, Tensor]:
        """An unknown speaker count: the speakers the diarizer finds in each mixture (detected_activity: at least a
        second of speech, at most max_speakers, in order of arrival), one pass each. mixture: the waveform [B, N],
        its [B] lengths and its sample rate. Returns [B, max_speakers, N] (the found speakers first, silence after),
        their scores [B, max_speakers] (at least 0.5 exactly for the found speakers, 0 after) and the lengths. A mixture
        where nobody is found gives no speaker: the caller decides what to restore then (sidon.mtsidon.infer)."""
        self._check_inference(waveform_lengths)
        waveform, lengths, sample_rate = mixture
        waveform, lengths = waveform.to(self.device), lengths.to(self.device)
        frames = inputs["input_features"].size(1)
        limit = self.max_speakers
        waves = torch.zeros(waveform.size(0), limit, int(waveform_lengths.max()), device=self.device)
        scores = torch.zeros(waveform.size(0), limit, device=self.device)
        for i in range(waveform.size(0)):
            probs = self.diarizer.speaker_probabilities(waveform[i:i + 1, :int(lengths[i])], sample_rate)
            target, background, score = detected_activity(probs[0].float(), frames, limit=limit)
            one = {key: value[i:i + 1] for key, value in inputs.items()}
            out = self.restore(one, waveform_lengths[i:i + 1], target[None], background[None])[0]  # [K, N_i]
            waves[i, :out.size(0), :out.size(1)] = out.to(waves.dtype)
            scores[i, :score.numel()] = score
        return waves, scores, waveform_lengths

    @torch.no_grad()
    def separate_top(self, inputs: dict[str, Tensor], waveform_lengths: Tensor,
                     mixture: tuple[Tensor, Tensor, int], speakers: int = 2) -> tuple[Tensor, Tensor]:
        """A known speaker count: the diarizer's `speakers` most active channels of each mixture, in order of
        arrival, one pass each (no threshold on the amount of speech). Returns [B, speakers, N] and the lengths.
        More than max_speakers are restored in groups of max_speakers, so that the memory in use stays that of
        max_speakers passes."""
        self._check_inference(waveform_lengths)
        waveform, lengths, sample_rate = mixture
        waveform, lengths = waveform.to(self.device), lengths.to(self.device)
        frames = inputs["input_features"].size(1)
        targets, backgrounds = [], []
        for i in range(waveform.size(0)):
            probs = self.diarizer.speaker_probabilities(waveform[i:i + 1, :int(lengths[i])], sample_rate)
            target, background = top_activity(probs.float(), speakers, frames)
            targets.append(target[0])
            backgrounds.append(background[0])
        target, background = torch.stack(targets), torch.stack(backgrounds)
        group = self.max_speakers
        if target.size(1) <= group:
            return self.restore(inputs, waveform_lengths, target, background), waveform_lengths
        waves = [self.restore(inputs, waveform_lengths, t, b)
                 for t, b in zip(target.split(group, 1), background.split(group, 1))]
        return torch.cat(waves, 1), waveform_lengths

    @torch.no_grad()
    def forward(self, mixture: Tensor, lengths: Tensor, sample_rate: int = 24000
                ) -> tuple[Tensor, Tensor, Tensor]:
        """Mono mixtures [B, N] at sample_rate with [B] lengths (at most 120 s) -> the detected speakers' waveforms
        [B, max_speakers, N24] at 24 kHz, their scores [B, max_speakers] and the [B] lengths (separate_detected)."""
        from sidon.dialoguesidon2.audio import extract_features

        inputs, output_lengths = extract_features(mixture.to(self.device), lengths.to(self.device), sample_rate)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return self.separate_detected(inputs, output_lengths.to(self.device), (mixture, lengths, sample_rate))
