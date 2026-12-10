"""The MT-Sidon Lightning module on CPU with tiny random weights: gradient flow, the masked MSE against the target
speaker's latent, the target draw, the reference and the diarized activities of training, the conditioner with
speaker kernels, optimizer and schedule, inference with given, detected and most active speakers, and rebuilding
from a checkpoint."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialoguesidon2_fixtures import LATENT  # noqa: E402
from mtsidon_fixtures import (HOP, background_of, differ, fresh_mtsidon, layerdrop_draws,  # noqa: E402
                              mixture_batch, mixture_features, mtsidon_cfg, pairs, probabilities, save_checkpoint,
                              sortformer_shape, stream_after, tiny_mtsidon, write_stage_files)

from sidon.dialoguesidon2.audio import extract_features  # noqa: E402
from sidon.model.dialoguesidon2.vae import encode_unpadded  # noqa: E402
from sidon.model.mtsidon.lightning_module import MTSidon  # noqa: E402
from sidon.model.mtsidon.sortformer import SortformerConfig  # noqa: E402
from sidon.model.mtsidon.speaker_kernel import oracle_activity, top_activity  # noqa: E402

WIDTH = 16  # the tiny conditioner's hidden size


def prepared(batch: dict) -> dict:
    """The batch with the mixture's input features, as MTSidon.losses hands it to target_batch."""
    return {**batch, "noisy_mixture_ssl_inputs": mixture_features(batch)[0]}


def only_active(batch: dict, *speakers: int) -> dict:
    """The batch with one eligible speaker per mixture, so the drawn target is known."""
    active = torch.zeros_like(batch["present"])
    for i, speaker in enumerate(speakers):
        active[i, speaker] = True
    return {**batch, "active": active}


def one_mixture(batch: dict, i: int) -> dict:
    """Mixture i alone, without padding."""
    n = int(batch["input_wav_lens"][i])
    return {"input_wav": batch["input_wav"][i:i + 1, :, :n], "present": batch["present"][i:i + 1],
            "active": batch["active"][i:i + 1], "noisy_mixture": batch["noisy_mixture"][i:i + 1, :n],
            "input_wav_lens": batch["input_wav_lens"][i:i + 1], "sr": batch["sr"]}


def others_of(activity: torch.Tensor) -> torch.Tensor:
    """[B, K, T] activities -> [B, K, T]: for each speaker the maximum over the other ones."""
    return torch.stack([torch.cat((activity[:, :k], activity[:, k + 1:]), 1).amax(1)
                        for k in range(activity.size(1))], 1)


def stand_in(spans: dict, calls: list | None = None):
    """A diarizer whose probabilities are `spans` (10-ms runs per channel) cut to each input's duration."""
    def speaker_probabilities(waveform, rate):
        if calls is not None:
            calls.append((tuple(waveform.shape), rate))
        p = probabilities(waveform.size(1) * 100 // rate, spans)
        return p[None].repeat(waveform.size(0), 1, 1)

    return speaker_probabilities


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_gradients_reach_only_the_conditioner_the_kernels_and_the_readout(self):
        model = tiny_mtsidon(diarized_fraction=1.0).train()  # every mixture goes through the diarizer
        torch.manual_seed(1)
        losses, count = model.losses(mixture_batch())
        self.assertEqual(count, 2)
        self.assertEqual(float(losses["diarized_share"]), 1.0)
        losses["loss"].backward()
        groups = set()
        for name, parameter in model.named_parameters():
            if name.startswith(("vae.", "diarizer.")) or "masked_spec_embed" in name:
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)
            else:
                self.assertTrue(parameter.requires_grad, name)
                self.assertIsNotNone(parameter.grad, name)
                groups.add(name.split(".")[0])
        self.assertEqual(groups, {"conditioner", "kernels", "readout"})
        for module in (model.kernels.target, model.kernels.background, model.readout, model.conditioner.encoder,
                       model.conditioner.feature_projection):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0.0)
        self.assertTrue(any(name.startswith("diarizer.sortformer.") for name, _ in model.named_parameters()))
        # The frozen parts stay in eval mode while the rest trains.
        self.assertFalse(model.vae.training or model.vae.ssl_model.training)
        self.assertFalse(model.diarizer.training or model.diarizer.sortformer.training)
        self.assertTrue(model.conditioner.training and model.kernels.training and model.readout.training)

    def test_the_loss_is_the_masked_mse_against_the_target_speakers_latent(self):
        """A readout that predicts zero leaves the mean square of the target's standardized latent over the
        mixture's own frames: of the drawn speaker's clean track, whatever the padding of the batch."""
        model = tiny_mtsidon()
        model.vae.sample_posterior = False  # the posterior mean: the target latent is repeatable
        batch = only_active(mixture_batch(seconds=(3.0, 2.4), speakers=(3, 2)), 2, 1)

        def latent(i: int, speaker: int) -> torch.Tensor:
            n = int(batch["input_wav_lens"][i])
            inputs, _ = extract_features(batch["input_wav"][i:i + 1, speaker, :n], batch["input_wav_lens"][i:i + 1],
                                         24000)
            z, frames = model.vae.encode(inputs)
            self.assertEqual(int(frames[0]), n // HOP)
            return z[0]

        def zeros(condition):
            return condition.new_zeros(*condition.shape[:2], LATENT)

        with patch.object(model.readout, "forward", side_effect=zeros):
            losses, count = model.losses(batch)
        self.assertEqual(count, 2)
        expected = torch.stack([latent(0, 2).square().mean(), latent(1, 1).square().mean()]).mean()
        torch.testing.assert_close(losses["assignment"], expected, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(losses["loss"], losses["assignment"])
        # Another speaker's latent has another mean square: the comparison tells the speakers apart.
        other = torch.stack([latent(0, 0).square().mean(), latent(1, 0).square().mean()]).mean()
        self.assertFalse(torch.allclose(losses["assignment"], other, rtol=1e-3))
        # With the model's own readout: the error of the inference path's prediction, per mixture, averaged.
        losses, _ = model.losses(batch)
        errors = []
        for i, speaker in enumerate((2, 1)):
            row = one_mixture(batch, i)
            activity = oracle_activity(row["input_wav"], row["input_wav"].size(-1) // HOP)[:, :3]
            prediction, _ = model.predict_latents(mixture_features(row)[0], activity[:, speaker:speaker + 1],
                                                  others_of(activity)[:, speaker:speaker + 1])
            errors.append((prediction[0, 0] - latent(i, speaker)).square().mean())
        torch.testing.assert_close(losses["assignment"], torch.stack(errors).mean(), rtol=1e-4, atol=1e-6)
        model.cfg["loss"]["assignment_weight"] = 0.25
        weighted, _ = model.losses(batch)
        torch.testing.assert_close(weighted["assignment"], losses["assignment"])
        torch.testing.assert_close(weighted["loss"], 0.25 * losses["assignment"])

    def test_the_target_is_drawn_among_the_active_present_speakers(self):
        """Mixture 0: three present speakers, two of them active, and an absent track with an active label and
        sound. Mixture 1: three present speakers, none active (the draw falls back on the present ones)."""
        model = tiny_mtsidon()
        model.vae.sample_posterior = False
        batch = mixture_batch(seconds=(3.0, 3.0), speakers=(3, 3))
        batch["input_wav"][:, 3] = 0.2 * torch.sin(torch.arange(72000) / 9.0)  # not in the mixture: never used
        batch["active"] = torch.tensor([[True, True, False, True], [False, False, False, False]])
        batch = prepared(batch)
        vad = oracle_activity(batch["input_wav"], 150)
        self.assertEqual(float(vad[:, 3].mean()), 1.0)
        latents = {}
        drawn = [set(), set()]
        eligible = [[0, 1], [0, 1, 2]]
        for seed in range(24):
            z, frames, target, background, stats = model.target_batch(batch, torch.Generator().manual_seed(seed))
            self.assertEqual([tuple(x.shape) for x in (z, frames, target, background)],
                             [(2, 150, LATENT), (2,), (2, 1, 150), (2, 1, 150)])
            self.assertEqual((frames.tolist(), stats), ([150, 150], {}))
            u = torch.rand(2, generator=torch.Generator().manual_seed(seed))
            for i in range(2):
                (speaker,) = [k for k in range(3) if torch.equal(target[i, 0], vad[i, k])]
                drawn[i].add(speaker)
                # One uniform draw per mixture: u in [k / n, (k + 1) / n) picks the k-th of the n eligible speakers.
                self.assertEqual(speaker, eligible[i][int(float(u[i]) * len(eligible[i]))])
                # The background is the other present speakers' activity, without the absent track.
                torch.testing.assert_close(background[i, 0], background_of(vad[i, :3], speaker), rtol=0, atol=0)
                if (i, speaker) not in latents:
                    inputs, _ = extract_features(batch["input_wav"][i:i + 1, speaker], batch["input_wav_lens"][i:i + 1],
                                                 24000)
                    latents[i, speaker] = model.vae.encode(inputs)[0][0]
                torch.testing.assert_close(z[i], latents[i, speaker], rtol=1e-4, atol=1e-5)
        self.assertEqual(drawn, [{0, 1}, {0, 1, 2}])
        # Without labels every present speaker is eligible.
        unlabelled = {key: value for key, value in batch.items() if key != "active"}
        drawn = set()
        for seed in range(24):
            target = model.target_batch(unlabelled, torch.Generator().manual_seed(seed))[2]
            drawn.update(k for k in range(4) if torch.equal(target[0, 0], vad[0, k]))
        self.assertEqual(drawn, {0, 1, 2})

    def test_batches_without_a_present_speaker_or_at_another_rate_are_refused(self):
        model = tiny_mtsidon()
        batch = prepared(mixture_batch())
        absent = {**batch, "present": torch.tensor([[True, True, True, False], [False, False, False, False]])}
        with self.assertRaisesRegex(ValueError, "present speaker"):
            model.target_batch(absent)
        with self.assertRaisesRegex(ValueError, "24 kHz"):
            model.target_batch({**batch, "sr": 16000})
        with self.assertRaisesRegex(ValueError, "present"):
            model.target_batch({**batch, "present": batch["present"][:, :3]})
        with self.assertRaisesRegex(ValueError, "input_wav"):
            model.target_batch({**batch, "input_wav": batch["input_wav"][:, 0]})

    def test_validation_keeps_the_reference_activities_and_training_takes_the_diarizers(self):
        model = tiny_mtsidon(diarized_fraction=1.0)
        batch = prepared(mixture_batch(seconds=(3.0, 3.0), speakers=(3, 3)))
        # Channel 2 hears speaker 0 (the first second), channel 0 speaker 1, channel 1 speaker 2.
        spans = {2: [(0, 100, 0.9)], 0: [(100, 200, 0.8)], 1: [(200, 300, 0.7)]}
        channel = {0: 2, 1: 0, 2: 1}
        at20 = pairs(probabilities(300, spans))
        vad = oracle_activity(batch["input_wav"], 150)
        calls = []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans, calls)):
            _, _, reference, reference_background, stats = model.target_batch(batch, torch.Generator().manual_seed(1))
            self.assertEqual((calls, stats), ([], {}))  # eval mode: the diarizer is not asked
            model.train()
            _, _, target, background, stats = model.target_batch(batch, torch.Generator().manual_seed(1))
        self.assertEqual(calls, [((2, 72000), 24000)])  # both mixtures in one call: they have one length
        for i in range(2):
            (speaker,) = [k for k in range(3) if torch.equal(reference[i, 0], vad[i, k])]
            torch.testing.assert_close(reference_background[i, 0], background_of(vad[i, :3], speaker), rtol=0, atol=0)
            # In training the same speaker's activity is its channel in the assignment, and the background every
            # other channel: what inference gives the kernels.
            torch.testing.assert_close(target[i, 0], at20[channel[speaker]], rtol=0, atol=0)
            torch.testing.assert_close(background[i, 0], background_of(at20, channel[speaker]), rtol=0, atol=0)
        self.assertEqual(set(stats), {"diarized_share", "diarized_agreement"})
        self.assertEqual(float(stats["diarized_share"]), 1.0)
        # The channels are the speakers' seconds; the VAD adds 0.1 s on both sides.
        self.assertGreater(float(stats["diarized_agreement"]), 0.85)
        self.assertLess(float(stats["diarized_agreement"]), 1.0)

    def test_the_diarizer_runs_once_per_length_on_the_unpadded_mixtures(self):
        model = tiny_mtsidon(diarized_fraction=1.0).train()
        batch = prepared(only_active(mixture_batch(seconds=(3.0, 2.0, 3.0), speakers=(3, 2, 1)), 0, 1, 0))
        spans = {0: [(0, 100, 0.9)], 1: [(100, 200, 0.9)], 2: [(200, 300, 0.9)]}
        calls = []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans, calls)):
            _, _, target, background, stats = model.target_batch(batch)
        self.assertEqual(calls, [((1, 48000), 24000), ((2, 72000), 24000)])
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((3, 1, 150), (3, 1, 150)))
        self.assertEqual(float(stats["diarized_share"]), 1.0)
        # The 2-s mixture's channels cover its 100 frames and go on with their last value over the padding.
        short = pairs(probabilities(200, spans))
        torch.testing.assert_close(target[1, 0, :100], short[1])
        torch.testing.assert_close(target[1, 0, 100:], torch.full((50,), 0.9))
        torch.testing.assert_close(background[1, 0, :100], short[0])
        self.assertEqual(float(background[1, 0, 100:].abs().sum()), 0.0)
        torch.testing.assert_close(target[0, 0], pairs(probabilities(300, spans))[0])

    def test_about_the_configured_share_of_the_mixtures_takes_the_diarizers(self):
        model = tiny_mtsidon(diarized_fraction=0.5).train()
        batch = prepared(mixture_batch(seconds=(1.0,) * 16, speakers=(2,) * 16))
        spans = {0: [(0, 50, 0.9)], 1: [(50, 100, 0.9)]}
        torch.manual_seed(0)
        shares = []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans)):
            for _ in range(10):
                shares.append(float(model.target_batch(batch)[4]["diarized_share"]))
        self.assertAlmostEqual(sum(shares) / len(shares), 0.5, delta=0.15)
        self.assertGreater(len(set(shares)), 1)  # drawn per mixture and per call
        # With a share of zero the diarizer is never asked and nothing is recorded.
        model.cfg["kernels"]["diarized_fraction"] = 0.0
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=AssertionError("diarizer used")):
            self.assertEqual(model.target_batch(batch)[4], {})

    def diarized_alone(self, union: bool, speakers: int):
        """One 2-s mixture whose target is speaker 0, in training with the diarizer's activities. The stand-in has
        channel 0 active in the first second and channel 1 in the second one."""
        model = tiny_mtsidon(diarized_fraction=1.0, single_speaker_union=union).train()
        batch = prepared(only_active(mixture_batch(seconds=(2.0,), speakers=(speakers,)), 0))
        spans = {0: [(0, 100, 0.9)], 1: [(100, 200, 0.8)]}
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans)):
            _, _, target, background, stats = model.target_batch(batch)
        return target[0, 0], background[0, 0], stats, pairs(probabilities(200, spans))

    def test_one_present_speaker_takes_every_channel_and_no_background(self):
        """The single-speaker union rule: speech the diarizer splits off to another channel is the target's."""
        target, background, stats, at20 = self.diarized_alone(True, 1)
        torch.testing.assert_close(target, at20.amax(0), rtol=0, atol=0)
        torch.testing.assert_close(target, torch.cat((torch.full((50,), 0.9), torch.full((50,), 0.8))))
        self.assertEqual(float(background.abs().sum()), 0.0)
        self.assertEqual(float(stats["single_union_share"]), 1.0)
        self.assertEqual(float(stats["diarized_agreement"]), 1.0)

    def test_without_the_union_rule_the_split_channel_is_background(self):
        target, background, stats, at20 = self.diarized_alone(False, 1)
        torch.testing.assert_close(target, at20[0], rtol=0, atol=0)
        torch.testing.assert_close(background, at20[1], rtol=0, atol=0)
        self.assertNotIn("single_union_share", stats)

    def test_two_present_speakers_keep_the_matched_channel_and_the_background(self):
        target, background, stats, at20 = self.diarized_alone(True, 2)
        torch.testing.assert_close(target, at20[0], rtol=0, atol=0)
        torch.testing.assert_close(background, at20[1], rtol=0, atol=0)
        self.assertEqual(float(stats["single_union_share"]), 0.0)

    def test_validation_steps_are_repeatable_and_draw_nothing_from_the_global_stream(self):
        """The target draw and the posterior draws of validation come from generators seeded per batch. The only
        global random numbers taken are the w2v-BERT encoders' own, one per layer and pass (layerdrop_draws)."""
        model = tiny_mtsidon(diarized_fraction=1.0)
        batch = mixture_batch()
        torch.manual_seed(0)
        state = torch.get_rng_state()
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=AssertionError("diarizer used")), \
                layerdrop_draws(model) as draws:
            first, again, other = (model.validation_step(batch, index) for index in (0, 0, 1))
        self.assertGreater(sum(draws), 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), stream_after(state, sum(draws))))
        self.assertTrue(torch.equal(first, again))
        self.assertFalse(torch.equal(first, other))  # other posterior draws, per batch index
        torch.manual_seed(123)  # whatever the global stream holds
        self.assertTrue(torch.equal(model.validation_step(batch, 0), first))

    def test_optimizer_groups_learning_rates_and_schedule(self):
        model = tiny_mtsidon()
        configured = model.configure_optimizers()
        optimizer = configured["optimizer"]
        new, conditioner = optimizer.param_groups
        self.assertEqual({id(p) for p in new["params"]},
                         {id(p) for module in (model.kernels, model.readout) for p in module.parameters()})
        self.assertEqual({id(p) for p in conditioner["params"]},
                         {id(p) for n, p in model.conditioner.named_parameters() if "masked_spec_embed" not in n})
        frozen = {id(p) for module in (model.vae, model.diarizer) for p in module.parameters()}
        self.assertFalse(frozen & {id(p) for group in optimizer.param_groups for p in group["params"]})
        self.assertEqual((new["betas"], new["weight_decay"]), ((0.9, 0.95), 0.0))
        self.assertEqual([group["initial_lr"] for group in optimizer.param_groups], [1e-4, 2e-5])
        self.assertEqual(configured["lr_scheduler"]["interval"], "step")
        scheduler = configured["lr_scheduler"]["scheduler"]
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.0, 0.0])  # warmup starts at 0
        for factor in scheduler.lr_lambdas:  # warmup, constant, cooldown to zero: both groups
            self.assertEqual([factor(step) for step in (1000, 2000, 159999, 180000, 200000)],
                             [0.5, 1.0, 1.0, 0.5, 0.0])
        for _ in range(1000):
            scheduler.step()
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.5e-4, 1e-5])
        # Without a conditioner rate every trainable weight is in one group.
        model.cfg["optim"]["conditioner_lr"] = None
        (group,) = model.configure_optimizers()["optimizer"].param_groups
        self.assertEqual({id(p) for p in group["params"]}, {id(p) for p in model.parameters() if p.requires_grad})


class ConditionerTests(unittest.TestCase):
    """encode_targeted: the conditioner run once per target speaker, with the kernels after the projection."""

    def setUp(self):
        torch.set_num_threads(2)
        self.model = tiny_mtsidon()
        self.batch = mixture_batch(seconds=(3.0, 2.4))
        self.inputs, _ = mixture_features(self.batch)
        generator = torch.Generator().manual_seed(0)
        self.target = torch.rand(2, 3, 150, generator=generator)
        self.background = torch.rand(2, 3, 150, generator=generator)

    def test_a_row_alone_equals_the_row_in_a_padded_batch(self):
        with torch.no_grad():
            out, lengths = self.model.encode_targeted(self.inputs, self.target, self.background)
            self.assertEqual((tuple(out.shape), lengths.tolist()), ((2, 3, 150, WIDTH), [150, 120]))
            self.assertTrue(bool((out[1, :, 120:] == 0).all()))
            alone_inputs, _ = mixture_features(one_mixture(self.batch, 1))
            self.assertEqual(alone_inputs["input_features"].size(1), 120)
            alone, alone_lengths = self.model.encode_targeted(alone_inputs, self.target[1:, :, :120],
                                                              self.background[1:, :, :120])
        self.assertEqual(alone_lengths.tolist(), [120])
        torch.testing.assert_close(out[1:, :, :120], alone, rtol=1e-4, atol=1e-5)
        # Activities on more frames than the row has are cut: the result is the same.
        with torch.no_grad():
            again, _ = self.model.encode_targeted(alone_inputs, self.target[1:], self.background[1:])
        torch.testing.assert_close(again, alone, rtol=0, atol=0)

    def test_k_speakers_in_one_call_equal_k_calls(self):
        with torch.no_grad():
            out, _ = self.model.encode_targeted(self.inputs, self.target, self.background)
            for k in range(3):
                one, lengths = self.model.encode_targeted(self.inputs, self.target[:, k:k + 1],
                                                          self.background[:, k:k + 1])
                self.assertEqual((tuple(one.shape), lengths.tolist()), ((2, 1, 150, WIDTH), [150, 120]))
                torch.testing.assert_close(out[:, k:k + 1], one, rtol=1e-4, atol=1e-5)
            # The activities make the difference between the speakers' passes, the target's and the background's.
            self.assertFalse(torch.allclose(out[:, 0], out[:, 1], atol=1e-3))
            swapped, _ = self.model.encode_targeted(self.inputs, self.background, self.target)
            self.assertFalse(torch.allclose(out, swapped, atol=1e-3))
            no_background, _ = self.model.encode_targeted(self.inputs, self.target, torch.zeros_like(self.target))
            self.assertFalse(torch.allclose(out, no_background, atol=1e-3))

    def test_with_silent_kernels_every_pass_is_the_plain_conditioner(self):
        """The kernels' last layers zeroed: each speaker's encoding is the conditioner's own forward pass on the
        row's frames, so the manual path (projection, masking, encoder) is the model's."""
        with torch.no_grad():
            for module in (self.model.kernels.target, self.model.kernels.background):
                module[3].weight.zero_()
                module[3].bias.zero_()
            out, lengths = self.model.encode_targeted(self.inputs, self.target, self.background)
            plain, plain_lengths = encode_unpadded(self.model.conditioner, self.inputs)
        self.assertEqual(lengths.tolist(), plain_lengths.tolist())
        for k in range(3):
            torch.testing.assert_close(out[:, k], plain, rtol=1e-4, atol=1e-5)

    def test_masks_must_be_valid_prefixes(self):
        inputs = {**self.inputs, "attention_mask": self.inputs["attention_mask"].clone()}
        inputs["attention_mask"][0, 40] = 0
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.model.encode_targeted(inputs, self.target, self.background)


class BuildTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_the_kernels_and_the_diarizer_come_from_their_own_seeded_streams(self):
        """Builds with different global seeds share the kernels and the stand-in diarizer and differ elsewhere, and
        the global stream goes on as if neither had been drawn."""
        first, second = tiny_mtsidon(seed=5), tiny_mtsidon(seed=6)
        for name in ("kernels", "diarizer"):
            a, b = getattr(first, name).state_dict(), getattr(second, name).state_dict()
            self.assertGreater(len(a), 0)
            for key, value in a.items():
                self.assertTrue(torch.equal(b[key], value), f"{name}.{key}")
        self.assertFalse(torch.equal(first.readout.projection.weight, second.readout.projection.weight))
        self.assertGreater(float(first.kernels.target[3].weight.detach().abs().sum()), 0.0)

        class NoDraw(nn.Module):
            def __init__(self):
                super().__init__()
                self.sortformer = nn.Identity()
                self.sortformer.cfg = SortformerConfig(**sortformer_shape())

        torch.manual_seed(5)
        MTSidon(mtsidon_cfg(), initialize_pretrained=False)
        after = torch.rand(4)
        torch.manual_seed(5)
        with patch("sidon.model.mtsidon.lightning_module.SpeakerKernels", side_effect=lambda *a, **k: nn.Identity()), \
                patch("sidon.model.mtsidon.lightning_module.build_diarizer", side_effect=lambda *a, **k: NoDraw()):
            MTSidon(mtsidon_cfg(), initialize_pretrained=False)
        self.assertTrue(torch.equal(torch.rand(4), after))

    def test_a_fresh_build_reads_the_stage_files_and_records_the_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            files = write_stage_files(Path(directory))
            model = fresh_mtsidon(files, diarized_fraction=0.5)
            statistics = torch.load(files["statistics_path"])
        # The frozen parts hold the files' weights.
        vae = files["vae"].state_dict()
        for key, value in model.vae.state_dict().items():
            if key not in ("mean", "var", "stats_ready"):
                self.assertTrue(torch.equal(value, vae[key]), key)
        self.assertTrue(bool(model.vae.stats_ready))
        torch.testing.assert_close(model.vae.mean, statistics["mean"])
        torch.testing.assert_close(model.vae.var, statistics["var"])
        for key, value in files["sortformer"].state_dict().items():
            self.assertTrue(torch.equal(model.diarizer.sortformer.state_dict()[key], value), key)
        # The config records what a rebuild needs: the VAE, the conditioner and the diarizer shapes.
        self.assertEqual(model.cfg["vae"]["hf_config"]["num_hidden_layers"], 2)
        self.assertEqual(model.cfg["conditioner"]["hf_config"]["num_hidden_layers"], 3)
        self.assertEqual(model.cfg["diarizer"]["sortformer"], sortformer_shape())
        self.assertEqual(model.cfg["kernels"]["diarized_fraction"], 0.5)
        self.assertEqual(model.hparams["cfg"], model.cfg)
        self.assertTrue(model.training and model.conditioner.training)
        self.assertFalse(model.vae.training or model.diarizer.sortformer.training)
        # So the model is rebuilt from its config and weights alone: no hub, and the files are gone.
        with patch("transformers.Wav2Vec2BertModel.from_pretrained", side_effect=AssertionError("hub used")):
            rebuilt = MTSidon(model.cfg, initialize_pretrained=False)
        rebuilt.load_state_dict(model.state_dict(), strict=True)
        batch = mixture_batch(seconds=(1.0,))
        outputs = [m.eval()(batch["noisy_mixture"], batch["input_wav_lens"], 24000) for m in (model, rebuilt)]
        for a, b in zip(*outputs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_a_fresh_build_needs_the_stage_files(self):
        paths = {"vae_checkpoint": "vae.ckpt", "statistics_path": "statistics.pt"}
        for missing in ("vae_checkpoint", "statistics_path"):
            cfg = {**mtsidon_cfg(), **paths, "diarizer": {"checkpoint": "diarizer.nemo"}, missing: None}
            with self.assertRaisesRegex(ValueError, missing):
                MTSidon(cfg)
        for value in (None, "", "???"):
            with self.assertRaisesRegex(ValueError, "diarizer.checkpoint"):
                MTSidon({**mtsidon_cfg(), **paths, "diarizer": {"checkpoint": value}})

    def test_a_checkpoint_rebuilds_the_model_without_the_hub_or_the_diarizer_file(self):
        model = tiny_mtsidon(seed=3, max_speakers=3)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():  # the diarizer's weights are not those of a build from the shape
            for parameter in model.diarizer.parameters():
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(model, Path(directory) / "last.ckpt")
            with patch("transformers.Wav2Vec2BertModel.from_pretrained", side_effect=AssertionError("hub used")):
                loaded = MTSidon.load_from_checkpoint(str(path), map_location="cpu", initialize_pretrained=False)
        self.assertEqual(loaded.cfg, model.cfg)
        self.assertEqual(loaded.max_speakers, 3)
        expected = model.state_dict()
        self.assertEqual(set(loaded.state_dict()), set(expected))
        self.assertTrue(any(key.startswith("diarizer.sortformer.") for key in expected))
        for key, value in loaded.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]), key)
        # The same model: the diarizer's own detection and the restored speakers.
        batch = mixture_batch(seconds=(2.0,))
        outputs = [m.eval()(batch["noisy_mixture"], batch["input_wav_lens"], 24000) for m in (model, loaded)]
        self.assertEqual(tuple(outputs[0][0].shape), (1, 3, 48000))
        for a, b in zip(*outputs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.model = tiny_mtsidon()
        # Channel 2 speaks 1.3 s from 0.2 s, channel 0 1.2 s from 1.0 s, channel 1 1.4 s from 1.6 s; channel 3
        # speaks 0.4 s only.
        self.spans = {2: [(20, 150, 0.9)], 0: [(100, 220, 0.8)], 1: [(160, 300, 0.9)], 3: [(200, 240, 0.9)]}

    def recorded_restore(self, seen: list):
        restore = self.model.restore

        def record(inputs, waveform_lengths, target, background):
            seen.append((target.clone(), background.clone()))
            return restore(inputs, waveform_lengths, target, background)

        return patch.object(self.model, "restore", side_effect=record)

    def test_restore_runs_one_pass_per_speaker_with_its_own_activities(self):
        model = self.model
        batch = mixture_batch(seconds=(3.0, 2.4))
        inputs, lengths = mixture_features(batch)
        target = oracle_activity(batch["input_wav"], 150)[:, :3]
        background = others_of(target)
        waves = model.restore(inputs, lengths, target, background)
        self.assertEqual(tuple(waves.shape), (2, 3, 72000))
        self.assertTrue(bool(torch.isfinite(waves).all()))
        self.assertTrue(bool((waves[1, :, 57600:] == 0).all()))  # zero after the shorter mixture's end
        self.assertTrue(bool((waves[1, :, :57000].abs().amax(-1) > 0).all()))
        for k in range(3):
            one = model.restore(inputs, lengths, target[:, k:k + 1], background[:, k:k + 1])
            torch.testing.assert_close(waves[:, k:k + 1], one, rtol=1e-4, atol=1e-5)
        self.assertTrue(differ(waves[:, 0], waves[:, 1]))
        # The waveforms are the decoded predictions of the standardized latents.
        latent, frames = model.predict_latents(inputs, target, background)
        self.assertEqual((tuple(latent.shape), frames.tolist()), ((2, 3, 150, LATENT), [150, 120]))
        self.assertTrue(bool((latent[1, :, 120:] == 0).all()))
        torch.testing.assert_close(waves, model.vae.decode(latent, frames, lengths), rtol=0, atol=0)
        # No speaker: no track, of the mixtures' length.
        self.assertEqual(tuple(model.restore(inputs, lengths, target[:, :0], background[:, :0]).shape), (2, 0, 72000))

    def test_detected_speakers_come_first_and_silence_after(self):
        model = self.model
        batch = mixture_batch(seconds=(3.0,))
        inputs, lengths = mixture_features(batch)
        p = probabilities(300, self.spans)
        seen = []
        with patch.object(model.diarizer, "speaker_probabilities", return_value=p[None]) as diarizer, \
                self.recorded_restore(seen):
            waves, scores, out_lengths = model.separate_detected(
                inputs, lengths, (batch["noisy_mixture"], batch["input_wav_lens"], 24000))
        self.assertEqual((tuple(waves.shape), tuple(scores.shape)), ((1, 4, 72000), (1, 4)))
        self.assertTrue(torch.equal(out_lengths, lengths))
        # Three channels speak a second or more: three tracks in order of arrival, then silence.
        self.assertTrue(bool((scores[0, :3] > 0.5).all()) and bool((scores[0, 3:] == 0).all()))
        torch.testing.assert_close(scores[0, :3], torch.tensor([0.65, 0.6, 0.7]))
        self.assertTrue(bool((waves[0, :3].abs().amax(-1) > 0).all()))
        self.assertEqual(float(waves[0, 3:].abs().sum()), 0.0)
        at20 = pairs(p)
        (target, background), = seen
        torch.testing.assert_close(target[0], at20[[2, 0, 1]], rtol=0, atol=0)
        torch.testing.assert_close(background[0], torch.stack([background_of(at20, c) for c in (2, 0, 1)]),
                                   rtol=0, atol=0)
        expected = model.restore(inputs, lengths, target, background)
        torch.testing.assert_close(waves[:, :3], expected, rtol=0, atol=0)
        # The diarizer is given the mixture's waveform and its sample rate.
        (waveform, rate), _ = diarizer.call_args
        self.assertEqual(rate, 24000)
        self.assertTrue(torch.equal(waveform, batch["noisy_mixture"]))

    def test_a_mixture_without_a_speaker_gives_no_track(self):
        batch = mixture_batch(seconds=(3.0,))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        for p in (torch.zeros(300, 8), probabilities(300, {3: [(200, 240, 0.9)], 5: [(0, 300, 0.4)]})):
            with patch.object(self.model.diarizer, "speaker_probabilities", return_value=p[None]):
                waves, scores, _ = self.model.separate_detected(inputs, lengths, mixture)
            self.assertEqual((tuple(waves.shape), tuple(scores.shape)), ((1, 4, 72000), (1, 4)))
            self.assertEqual((float(waves.abs().sum()), float(scores.abs().sum())), (0.0, 0.0))

    def test_at_most_max_speakers_are_restored(self):
        model = self.model
        batch = mixture_batch(seconds=(3.0,))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        # Five speakers of 1.4 to 2.0 s: channels 0 and 2 speak most, channel 4 arrives last.
        spans = {k: [(a, b, 0.9)] for k, (a, b) in enumerate([(0, 200), (20, 160), (40, 240), (60, 240), (100, 280)])}
        p = probabilities(300, spans)
        self.assertEqual(model.max_speakers, 4)
        seen = []
        with patch.object(model.diarizer, "speaker_probabilities", return_value=p[None]), self.recorded_restore(seen):
            waves, scores, _ = model.separate_detected(inputs, lengths, mixture)
            model.cfg["kernels"]["max_speakers"] = 2
            self.assertEqual(model.max_speakers, 2)
            two, two_scores, _ = model.separate_detected(inputs, lengths, mixture)
        self.assertEqual((tuple(waves.shape), tuple(two.shape)), ((1, 4, 72000), (1, 2, 72000)))
        self.assertTrue(bool((scores > 0.5).all()) and bool((two_scores > 0.5).all()))
        at20 = pairs(p)
        torch.testing.assert_close(seen[0][0][0], at20[[0, 2, 3, 4]], rtol=0, atol=0)  # without the least active
        torch.testing.assert_close(seen[1][0][0], at20[[0, 2]], rtol=0, atol=0)
        # The speakers beyond the limit stay in the background.
        torch.testing.assert_close(seen[1][1][0, 0], background_of(at20, 0), rtol=0, atol=0)
        # So the two most active speakers' tracks are the same under both limits.
        torch.testing.assert_close(two, waves[:, :2], rtol=1e-4, atol=1e-5)

    def test_mixtures_of_a_batch_are_diarized_alone_on_their_own_samples(self):
        model = self.model
        batch = mixture_batch(seconds=(3.0, 2.4))
        inputs, lengths = mixture_features(batch)
        spans = {1: [(0, 120, 0.9)], 0: [(110, 240, 0.9)]}
        calls = []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans, calls)):
            waves, scores, _ = model.separate_detected(
                inputs, lengths, (batch["noisy_mixture"], batch["input_wav_lens"], 24000))
            alone_batch = one_mixture(batch, 1)
            alone_inputs, alone_lengths = mixture_features(alone_batch)
            alone, alone_scores, _ = model.separate_detected(
                alone_inputs, alone_lengths, (alone_batch["noisy_mixture"], alone_batch["input_wav_lens"], 24000))
        self.assertEqual(calls, [((1, 72000), 24000), ((1, 57600), 24000), ((1, 57600), 24000)])
        self.assertEqual(tuple(waves.shape), (2, 4, 72000))
        self.assertTrue(bool((scores[:, :2] > 0.5).all()) and bool((scores[:, 2:] == 0).all()))
        self.assertTrue(bool((waves[1, :, 57600:] == 0).all()))
        torch.testing.assert_close(waves[1:, :, :57600], alone, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(scores[1:], alone_scores)

    def test_more_speakers_than_max_speakers_are_restored_in_groups(self):
        """Six of the diarizer's channels with max_speakers 4: two calls of restore (4 and 2 speakers), joined in
        order of arrival and equal to one call with all six; up to max_speakers it is one call."""
        model = self.model
        self.assertEqual(model.max_speakers, 4)
        batch = mixture_batch(seconds=(3.0, 2.4))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        spans = {c: [(20 + 40 * c, 80 + 40 * c, 0.9)] for c in range(6)}
        seen = []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans)), \
                self.recorded_restore(seen):
            four, _ = model.separate_top(inputs, lengths, mixture, speakers=4)
            self.assertEqual([tuple(t.shape[:2]) for t, _ in seen], [(2, 4)])
            del seen[:]
            six, out_lengths = model.separate_top(inputs, lengths, mixture, speakers=6)
        self.assertEqual([tuple(t.shape[:2]) for t, _ in seen], [(2, 4), (2, 2)])
        self.assertEqual((tuple(four.shape), tuple(six.shape)), ((2, 4, 72000), (2, 6, 72000)))
        self.assertTrue(torch.equal(out_lengths, lengths))
        target = torch.cat([t for t, _ in seen], 1)
        background = torch.cat([b for _, b in seen], 1)
        expected_target, expected_background = top_activity(probabilities(300, spans)[None], 6, 150)
        torch.testing.assert_close(target[0], expected_target[0], rtol=0, atol=0)
        torch.testing.assert_close(background[0], expected_background[0], rtol=0, atol=0)
        torch.testing.assert_close(six, model.restore(inputs, lengths, target, background), rtol=1e-4, atol=1e-5)
        self.assertTrue(bool((six[0].abs().amax(-1) > 0).all()))

    def test_a_known_speaker_count_takes_the_most_active_channels(self):
        model = self.model
        batch = mixture_batch(seconds=(3.0, 2.4))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        calls, seen = [], []
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(self.spans, calls)), \
                self.recorded_restore(seen):
            waves, out_lengths = model.separate_top(inputs, lengths, mixture, speakers=2)
            four, _ = model.separate_top(inputs, lengths, mixture, speakers=4)
            default, _ = model.separate_top(inputs, lengths, mixture)
        self.assertEqual(calls[:2], [((1, 72000), 24000), ((1, 57600), 24000)])
        self.assertTrue(torch.equal(out_lengths, lengths))
        self.assertEqual((tuple(waves.shape), tuple(four.shape)), ((2, 2, 72000), (2, 4, 72000)))
        torch.testing.assert_close(default, waves, rtol=0, atol=0)  # two speakers unless told
        # Mixture 0 (3 s): channels 1 and 2 are the most active, and channel 2 arrives first. Mixture 1 (2.4 s):
        # channel 1 has 0.8 s only, so channels 2 and 0. The activities are padded to the batch's frames.
        whole, cut = pairs(probabilities(300, self.spans)), pairs(probabilities(240, self.spans))
        target, background = seen[0]
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((2, 2, 150), (2, 2, 150)))
        torch.testing.assert_close(target[0], whole[[2, 1]], rtol=0, atol=0)
        torch.testing.assert_close(background[0, 0], background_of(whole, 2), rtol=0, atol=0)
        torch.testing.assert_close(target[1, :, :120], cut[[2, 0]], rtol=0, atol=0)
        torch.testing.assert_close(background[1, 1, :120], background_of(cut, 0), rtol=0, atol=0)
        for i, p in enumerate((probabilities(300, self.spans), probabilities(240, self.spans))):
            expected_target, expected_background = top_activity(p[None], 2, 150)
            torch.testing.assert_close(target[i], expected_target[0], rtol=0, atol=0)
            torch.testing.assert_close(background[i], expected_background[0], rtol=0, atol=0)
        torch.testing.assert_close(waves, model.restore(inputs, lengths, target, background), rtol=0, atol=0)
        # Four speakers: the 0.4-s channel is restored as well (no minimum of speech), in order of arrival.
        torch.testing.assert_close(seen[1][0][0], whole[[2, 0, 1, 3]], rtol=0, atol=0)
        self.assertTrue(bool((four[0].abs().amax(-1) > 0).all()))
        self.assertTrue(bool((four[1, :, 57600:] == 0).all()))

    def test_forward_restores_the_detected_speakers_of_mixtures_at_any_rate(self):
        model = self.model
        generator = torch.Generator().manual_seed(0)
        mixture = 0.1 * torch.randn(2, 32000, generator=generator)  # 2.0 and 1.5 s at 16 kHz
        mixture[1, 24000:] = 0
        lengths = torch.tensor([32000, 24000])
        calls = []
        spans = {5: [(0, 110, 0.9)], 2: [(40, 150, 0.9)]}  # two speakers in both mixtures
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans, calls)):
            waves, scores, out_lengths = model(mixture, lengths, 16000)
        self.assertEqual(calls, [((1, 32000), 16000), ((1, 24000), 16000)])
        self.assertEqual(out_lengths.tolist(), [48000, 36000])  # at 24 kHz
        self.assertEqual((tuple(waves.shape), tuple(scores.shape)), ((2, 4, 48000), (2, 4)))
        self.assertTrue(bool((scores[:, :2] > 0.5).all()) and bool((scores[:, 2:] == 0).all()))
        self.assertTrue(bool((waves[:, :2, :36000].abs().amax(-1) > 0).all()))
        self.assertTrue(bool((waves[1, :, 36000:] == 0).all()) and bool((waves[:, 2:] == 0).all()))
        inputs, feature_lengths = extract_features(mixture, lengths, 16000)
        with patch.object(model.diarizer, "speaker_probabilities", side_effect=stand_in(spans)):
            expected, _, _ = model.separate_detected(inputs, feature_lengths, (mixture, lengths, 16000))
        torch.testing.assert_close(waves, expected, rtol=0, atol=0)
        # With the model's own (random) diarizer: the same layout, whatever it detects.
        waves, scores, out_lengths = model(mixture, lengths, 16000)
        self.assertEqual((tuple(waves.shape), tuple(scores.shape)), ((2, 4, 48000), (2, 4)))
        self.assertTrue(bool(torch.isfinite(waves).all()))
        self.assertTrue(bool(((scores == 0) | (scores > 0.5)).all()) and bool((scores <= 1).all()))
        found = scores > 0.5
        self.assertTrue(bool((found[:, :-1].int() >= found[:, 1:].int()).all()))  # the found speakers first
        self.assertTrue(bool((waves.abs().amax(-1)[~found] == 0).all()))

    def test_inputs_over_120_s_or_empty_are_refused(self):
        model = self.model
        batch = mixture_batch(seconds=(1.0,))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        activity = torch.ones(1, 1, 50)
        for bad in (torch.tensor([120 * 24000 + 1]), torch.tensor([0])):
            with self.assertRaisesRegex(ValueError, "120"):
                model.restore(inputs, bad, activity, activity)
            with self.assertRaisesRegex(ValueError, "120"):
                model.separate_detected(inputs, bad, mixture)
            with self.assertRaisesRegex(ValueError, "120"):
                model.separate_top(inputs, bad, mixture, 2)
        with self.assertRaisesRegex(ValueError, "120"):
            model(torch.zeros(1, 120 * 24000 + 1), torch.tensor([120 * 24000 + 1]), 24000)
        # Exactly 120 s is accepted.
        empty = model.restore(inputs, torch.tensor([120 * 24000]), activity[:, :0], activity[:, :0])
        self.assertEqual(tuple(empty.shape), (1, 0, 120 * 24000))

    def test_inference_is_refused_in_training_mode(self):
        model = self.model.train()
        batch = mixture_batch(seconds=(1.0,))
        inputs, lengths = mixture_features(batch)
        mixture = (batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        activity = torch.ones(1, 1, 50)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            model.restore(inputs, lengths, activity, activity)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            model.separate_detected(inputs, lengths, mixture)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            model.separate_top(inputs, lengths, mixture, 2)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            model(batch["noisy_mixture"], batch["input_wav_lens"], 24000)
        self.assertEqual(tuple(model.eval().restore(inputs, lengths, activity, activity).shape), (1, 1, 24000))


if __name__ == "__main__":
    unittest.main()
