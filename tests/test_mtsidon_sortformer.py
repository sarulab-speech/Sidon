"""The Sortformer diarizer in plain PyTorch and its streaming loop, on tiny random models: shapes and frame rates,
determinism, the frozen Diarizer wrapper, building from a shape or from a .nemo file, and the streaming pass against
the offline one."""

import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtsidon_fixtures import nemo_config, sortformer_shape, tiny_sortformer, write_nemo, write_tar  # noqa: E402

from sidon.model.mtsidon.sortformer import (Diarizer, FeatureStacking, SortformerConfig,  # noqa: E402
                                            SortformerModel, build_diarizer, convert_nemo_state_dict,
                                            load_sortformer, read_nemo)
from sidon.model.mtsidon.sortformer_streaming import (StreamingConfig, chunk_plan, downsample_preds,  # noqa: E402
                                                      stream_probabilities)

RATE = 16000
TEN_MS = 160  # samples per probability frame at the diarizer's rate
# A front end with 1-ms frames, for recordings of many streaming steps at a small cost, and streaming settings whose
# speaker cache fills and is compressed within a few steps.
SMALL_FRONT_END = dict(n_fft=64, win_length=48, hop_length=16, d_model=32, ff_dim=64, hidden=12, pos_max_len=600)
SMALL_STREAMING = StreamingConfig(chunk_len=6, chunk_right_context=2, fifo_len=2, spkcache_len=12,
                                  spkcache_update_period=5)


def noise(*shape, seed: int = 0, scale: float = 0.1) -> torch.Tensor:
    return scale * torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_shapes_and_frame_rates(self):
        """3 s at 16 kHz: 300 feature frames of 10 ms, 38 encoder frames of 80 ms (the last one padded), and one
        row of probabilities per 10 ms of the encoder frames."""
        model = tiny_sortformer()
        cfg = model.cfg
        self.assertEqual((cfg.sample_rate, cfg.hop_length, cfg.subsampling, cfg.upsample), (RATE, TEN_MS, 8, 8))
        self.assertAlmostEqual(cfg.encoder_frame_seconds, 0.08)
        self.assertEqual(cfg.head_dim, cfg.d_model // cfg.n_heads)
        wave = noise(2, 3 * RATE)
        with torch.no_grad():
            features, frames = model.frontend(wave, torch.tensor([3 * RATE, 2 * RATE]))
            self.assertEqual(tuple(features.shape), (2, cfg.n_mels, 301))
            self.assertEqual(frames.tolist(), [300, 200])
            self.assertTrue(bool((features[1, :, 200:] == 0).all()))  # masked beyond the row's length
            self.assertTrue(bool((features[0, :, :300] != 0).any(0).all()))
            features, _ = model.frontend(wave, torch.tensor([3 * RATE, 3 * RATE]))
            x = model.encoder.pre_encode(features[:, :, :300].transpose(1, 2))
            self.assertEqual(tuple(x.shape), (2, 38, cfg.d_model))
            states = model.encoder.hidden_states(x)
            self.assertEqual(len(states), cfg.n_layers + 1)
            self.assertTrue(all(tuple(state.shape) == (2, 38, cfg.d_model) for state in states))
            torch.testing.assert_close(model.encoder(x), states[-1], rtol=0, atol=0)
            probabilities = model.head(states[-1])
        self.assertEqual(tuple(probabilities.shape), (2, 38 * cfg.upsample, cfg.n_spk))
        self.assertTrue(bool(((probabilities >= 0) & (probabilities <= 1)).all()))
        self.assertFalse(torch.allclose(probabilities[0], probabilities[1]))
        # The wrapper runs the same three steps.
        out = Diarizer(model).speaker_probabilities(wave, RATE)
        torch.testing.assert_close(out, probabilities, rtol=0, atol=0)
        # One row per 10 ms: the input's 300 frames, rounded up to whole 80-ms encoder frames.
        for seconds, rows in ((3.0, 304), (0.8, 80), (0.81, 88), (1.275, 128)):
            out = Diarizer(model).speaker_probabilities(noise(1, int(round(seconds * RATE))), RATE)
            self.assertEqual(tuple(out.shape), (1, rows, cfg.n_spk), seconds)

    def test_feature_stacking_pads_the_last_encoder_frame_with_zeros(self):
        cfg = SortformerConfig(**sortformer_shape())
        stacking = FeatureStacking(cfg)
        x = noise(2, 10, cfg.n_mels)
        with torch.no_grad():
            out = stacking(x)
            padded = torch.cat((x, torch.zeros(2, 6, cfg.n_mels)), 1).reshape(2, 2, 8 * cfg.n_mels)
            torch.testing.assert_close(out, stacking.proj(padded), rtol=0, atol=0)
        self.assertEqual(tuple(out.shape), (2, 2, cfg.d_model))

    def test_the_head_is_zero_beyond_the_given_lengths(self):
        model = tiny_sortformer()
        x = noise(2, 12, model.cfg.d_model, scale=1.0)
        with torch.no_grad():
            out = model.head(model.encoder(x, torch.tensor([12, 5])), torch.tensor([12, 5]))
        self.assertEqual(tuple(out.shape), (2, 96, model.cfg.n_spk))
        self.assertTrue(bool((out[1, 40:] == 0).all()))
        self.assertTrue(bool((out[1, :40] > 0).all()) and bool((out[0] > 0).all()))

    def test_eval_mode_is_deterministic_and_rows_are_independent(self):
        diarizer = Diarizer(tiny_sortformer(seed=3))
        wave = noise(3, 2 * RATE, seed=1)
        first, again = diarizer.speaker_probabilities(wave, RATE), diarizer.speaker_probabilities(wave, RATE)
        self.assertTrue(torch.equal(first, again))
        for row in range(3):
            alone = diarizer.speaker_probabilities(wave[row:row + 1], RATE)
            torch.testing.assert_close(first[row:row + 1], alone, rtol=1e-4, atol=1e-4)
        # Another model, other probabilities: the comparison above is not between constants.
        other = Diarizer(tiny_sortformer(seed=4)).speaker_probabilities(wave, RATE)
        self.assertFalse(torch.allclose(first, other, atol=1e-3))


class DiarizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_any_sample_rate_is_resampled_to_the_models(self):
        import torchaudio

        diarizer = Diarizer(tiny_sortformer())
        wave24 = noise(2, 3 * 24000)
        out = diarizer.speaker_probabilities(wave24, 24000)
        self.assertEqual(tuple(out.shape), (2, 304, 4))  # 3 s: as the 48,000 samples at 16 kHz
        wave16 = torchaudio.transforms.Resample(24000, RATE)(wave24)
        self.assertEqual(wave16.size(-1), 3 * RATE)
        torch.testing.assert_close(out, diarizer.speaker_probabilities(wave16, RATE), rtol=1e-5, atol=1e-5)
        self.assertEqual(tuple(diarizer.speaker_probabilities(noise(1, 8000), 8000).shape), (1, 104, 4))
        # One resampler per input rate, none for the model's own rate, and none of them in the weights.
        diarizer.speaker_probabilities(wave24, 24000)
        self.assertEqual(sorted(rate for rate, _ in diarizer._resamplers), [8000, 24000])
        self.assertEqual(set(diarizer.state_dict()), {f"sortformer.{key}" for key in diarizer.sortformer.state_dict()})
        self.assertIs(diarizer.resample(wave16, RATE), wave16)

    def test_the_model_is_frozen_and_stays_in_eval_mode(self):
        with torch.random.fork_rng(devices=[]):
            sortformer = SortformerModel(SortformerConfig(**sortformer_shape()))  # as built: training, with gradients
        self.assertTrue(sortformer.training and all(p.requires_grad for p in sortformer.parameters()))
        diarizer = Diarizer(sortformer)
        self.assertGreater(len(list(diarizer.parameters())), 10)
        self.assertTrue(all(not p.requires_grad for p in diarizer.parameters()))
        self.assertTrue(all(not module.training for module in diarizer.sortformer.modules()))
        self.assertIs(diarizer.train(), diarizer)
        self.assertTrue(all(not module.training for module in diarizer.sortformer.modules()))
        diarizer.train(False)
        self.assertTrue(all(not module.training for module in diarizer.sortformer.modules()))
        out = diarizer.speaker_probabilities(noise(1, RATE).requires_grad_(True), RATE)
        self.assertFalse(out.requires_grad)
        # The position tables are computed, not stored.
        self.assertFalse(any("rope" in key for key in diarizer.state_dict()))


class BuildTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_a_build_from_a_shape_is_reproducible_and_leaves_the_global_stream(self):
        shape = sortformer_shape()
        torch.manual_seed(5)
        expected = torch.rand(3)
        torch.manual_seed(5)
        first = build_diarizer(None, shape)
        self.assertTrue(torch.equal(torch.rand(3), expected))
        torch.manual_seed(6)
        torch.rand(7)
        second = build_diarizer(None, shape)
        self.assertEqual(set(first.state_dict()), set(second.state_dict()))
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(second.state_dict()[key], value), key)
        self.assertEqual(dataclasses.asdict(first.sortformer.cfg), shape)
        self.assertFalse(first.sortformer.training)
        self.assertTrue(all(not p.requires_grad for p in first.parameters()))
        # Random weights and NeMo's front end: a symmetric Hann window and a mel filter bank.
        self.assertGreater(float(first.sortformer.encoder.pre_encode.proj.weight.abs().sum()), 0.0)
        frontend = first.sortformer.frontend
        torch.testing.assert_close(frontend.window, torch.hann_window(400, periodic=False))
        self.assertEqual(tuple(frontend.fb.shape), (1, 16, 257))
        self.assertTrue(bool((frontend.fb >= 0).all()) and bool((frontend.fb.sum(-1) > 0).all()))
        probabilities = first.speaker_probabilities(noise(1, RATE), RATE)
        self.assertTrue(bool(torch.isfinite(probabilities).all()))
        torch.testing.assert_close(second.speaker_probabilities(noise(1, RATE), RATE), probabilities, rtol=0, atol=0)

    def test_a_build_from_a_nemo_file_takes_its_shape_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diarizer.nemo"
            reference = write_nemo(path, seed=1, n_layers=3)
            torch.manual_seed(5)
            expected = torch.rand(3)
            torch.manual_seed(5)
            diarizer = build_diarizer(path, sortformer_shape())  # the shape is the file's, not the given one
            self.assertTrue(torch.equal(torch.rand(3), expected))
            loaded = load_sortformer(path)
        self.assertEqual(dataclasses.asdict(diarizer.sortformer.cfg), sortformer_shape(n_layers=3))
        state = diarizer.sortformer.state_dict()
        self.assertEqual(set(state), set(reference.state_dict()))
        for key, value in reference.state_dict().items():
            self.assertEqual(state[key].dtype, torch.float32, key)
            self.assertTrue(torch.equal(state[key], value), key)
            self.assertTrue(torch.equal(loaded.state_dict()[key], value), key)
        self.assertFalse(loaded.training)
        self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
        wave = noise(1, 2 * RATE)
        torch.testing.assert_close(diarizer.speaker_probabilities(wave, RATE),
                                   Diarizer(reference).speaker_probabilities(wave, RATE), rtol=0, atol=0)

    def test_the_nemo_file_is_read_as_stored_and_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diarizer.nemo"
            reference = write_nemo(path)
            cfg, stored = read_nemo(path)
            self.assertEqual(cfg, nemo_config(reference.cfg))
            self.assertTrue(all(value.dtype == torch.bfloat16 for value in stored.values()))
            self.assertIn("preprocessor.featurizer.window", stored)
            self.assertIn("sortformer_modules.hidden_to_spks.weight", stored)
            converted = convert_nemo_state_dict(stored)
            # The training-only heads are dropped and every other tensor is one of the model's.
            self.assertEqual(set(converted), set(reference.state_dict()))
            self.assertEqual(len(stored), len(converted) + 2)
            with self.assertRaisesRegex(KeyError, "decoder.weight"):
                convert_nemo_state_dict({**stored, "decoder.weight": torch.zeros(1)})
            # A file without the weights is not a model.
            broken = write_tar(Path(directory) / "broken.nemo", {"model_config.yaml": b"sample_rate: 16000\n"})
            with self.assertRaisesRegex(FileNotFoundError, "model_weights.ckpt"):
                read_nemo(broken)

    def test_settings_the_port_does_not_cover_are_refused(self):
        cfg = nemo_config(SortformerConfig(**sortformer_shape()))
        self.assertEqual(dataclasses.asdict(SortformerConfig.from_nemo_yaml(cfg)), sortformer_shape())
        for section, key, value in (("preprocessor", "normalize", "per_feature"),
                                    ("encoder", "self_attention_model", "rel_pos"),
                                    ("encoder", "subsampling", "dw_striding"), ("encoder", "xscaling", True),
                                    ("sortformer_modules", "use_learnable_sil_emb", False)):
            other = {**cfg, section: {**cfg[section], key: value}}
            with self.assertRaisesRegex(NotImplementedError, key):
                SortformerConfig.from_nemo_yaml(other)
        for key, value in (("streaming_mode", False), ("high_resolution", False), ("output_subsampling_factor", 2)):
            with self.assertRaisesRegex(NotImplementedError, key):
                SortformerConfig.from_nemo_yaml({**cfg, key: value})


class StreamingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_the_chunks_cover_every_frame_once(self):
        plan = chunk_plan(150, SMALL_STREAMING, 8)
        covered = [frame for start, end, _, _ in plan for frame in range(start, end)]
        self.assertEqual(covered, list(range(150)))
        self.assertEqual(plan[0], (0, 48, 0, 16))
        self.assertEqual(plan[-1], (144, 150, 0, 0))
        # The default configuration: 27.2-s chunks with 3.2 s of right context, 30.4 s.
        self.assertEqual(chunk_plan(3000, StreamingConfig(), 8), [(0, 2720, 0, 280), (2720, 3000, 0, 0)])
        self.assertEqual(chunk_plan(2720, StreamingConfig(), 8), [(0, 2720, 0, 0)])

    def test_a_recording_within_one_chunk_equals_the_offline_pass(self):
        """The module's statement for the default configuration: at most 27.2 s takes one step and equals
        Diarizer.speaker_probabilities (whose rows go on to the end of the last 80-ms encoder frame)."""
        model = tiny_sortformer(seed=1)
        offline = Diarizer(model)
        for samples in (5 * RATE, 5 * RATE + 3 * TEN_MS + 7, 2720 * TEN_MS):
            wave = noise(samples, seed=samples, scale=0.3)
            rows = samples // TEN_MS
            self.assertEqual(len(chunk_plan(rows, StreamingConfig(), 8)), 1)
            streamed = stream_probabilities(model, wave)
            self.assertEqual(tuple(streamed.shape), (rows, model.cfg.n_spk))
            expected = offline.speaker_probabilities(wave[None], RATE)[0]
            self.assertEqual(expected.size(0), -(-rows // 8) * 8)
            torch.testing.assert_close(streamed, expected[:rows], rtol=1e-5, atol=1e-5)

    def test_a_longer_recording_gets_one_row_per_10_ms(self):
        """60 s with the default configuration: three steps, the speaker cache compressed after the first."""
        model = tiny_sortformer(seed=2)
        wave = noise(60 * RATE + 100, scale=0.3)
        self.assertEqual(len(chunk_plan(6000, StreamingConfig(), 8)), 3)
        probabilities = stream_probabilities(model, wave)
        self.assertEqual(tuple(probabilities.shape), (6000, model.cfg.n_spk))
        self.assertEqual(probabilities.dtype, torch.float32)
        self.assertTrue(bool(((probabilities >= 0) & (probabilities <= 1)).all()))
        self.assertTrue(torch.equal(stream_probabilities(model, wave), probabilities))
        # The first chunk is computed with its right context, the later ones with the cache and the FIFO in front:
        # the streaming pass is not the offline one cut in pieces.
        offline = Diarizer(model).speaker_probabilities(wave[None, :2720 * TEN_MS], RATE)[0]
        self.assertFalse(torch.allclose(probabilities[:2720], offline, atol=1e-4))

    def test_many_steps_stream_past_the_position_table(self):
        """9,600 feature frames are 1,200 encoder frames, twice the position table: each step only sees the cache,
        the FIFO and its chunk."""
        model = tiny_sortformer(seed=2, **SMALL_FRONT_END)
        wave = noise(16 * 9600, scale=0.3)
        self.assertEqual(len(chunk_plan(9600, SMALL_STREAMING, 8)), 200)
        probabilities = stream_probabilities(model, wave, SMALL_STREAMING)
        self.assertEqual(tuple(probabilities.shape), (9600, model.cfg.n_spk))
        self.assertTrue(bool(((probabilities >= 0) & (probabilities <= 1)).all()))
        # With these settings, too, a recording within one chunk is the offline pass.
        one = StreamingConfig(chunk_len=50, chunk_right_context=4, fifo_len=4, spkcache_len=24,
                              spkcache_update_period=10)
        streamed = stream_probabilities(model, wave[:16 * 300], one)
        with torch.no_grad():
            features, frames = model.frontend(wave[None, :16 * 300], torch.tensor([16 * 300]))
            x = model.encoder.pre_encode(features[:, :, :int(frames[0])].transpose(1, 2))
            expected = model.head(model.encoder(x))[0]
        self.assertEqual(streamed.size(0), 300)
        torch.testing.assert_close(streamed, expected[:300], rtol=1e-5, atol=1e-5)

    def test_the_inputs_are_checked(self):
        model = tiny_sortformer()
        with self.assertRaisesRegex(ValueError, "mono"):
            stream_probabilities(model, noise(1, RATE))
        for settings in ({"chunk_len": 0}, {"spkcache_len": 0}, {"spkcache_update_period": 0}, {"fifo_len": -1},
                         {"chunk_right_context": -1}, {"chunk_left_context": -1}):
            with self.assertRaises(ValueError, msg=str(settings)):
                StreamingConfig(**settings)

    def test_predictions_are_averaged_to_the_encoder_rate(self):
        preds = torch.arange(20.0).reshape(1, 10, 2)
        out = downsample_preds(preds, 4)
        self.assertEqual(tuple(out.shape), (1, 3, 2))
        torch.testing.assert_close(out[0, 0], preds[0, :4].mean(0))
        torch.testing.assert_close(out[0, 1], preds[0, 4:8].mean(0))
        torch.testing.assert_close(out[0, 2], preds[0, 8:].mean(0))  # the partial last window: its own mean


class CacheRefreshTests(unittest.TestCase):
    def test_refresh_starts_only_after_the_first_compression(self):
        from sidon.model.mtsidon.sortformer_streaming import (
            CompressionConfig, StreamingConfig, StreamingState, streaming_update,
        )

        cfg = CompressionConfig()
        # At first compression all frames are new, even beyond index spkcache_len.
        def run(refresh):
            sc = StreamingConfig(fifo_len=0, spkcache_len=10, refresh_cache=refresh)
            x = torch.arange(16.).view(1, 16, 1)
            p = torch.zeros(1, 16, 2)
            p[:, :4, 0] = p[:, 5:9, 1] = 0.999
            p[:, 10:, 0] = 0.76
            state = streaming_update(StreamingState.empty(1, 1, "cpu"), x, p, 0, 0, sc, cfg, torch.zeros(1))
            # The second step has new speech competing with a compressed history.
            tail = torch.full((1, 6, 1), 42.)
            after = streaming_update(state, tail, p, 0, 0, sc, cfg, torch.zeros(1))
            return state, after

        first, old = run(False)
        other, new = run(True)
        assert first.compressed and torch.equal(first.spkcache, other.spkcache)
        assert torch.equal(first.spkcache_preds, other.spkcache_preds)
        assert old.spkcache.shape == new.spkcache.shape == (1, 10, 1)
        assert not (old.spkcache == 42).any()
        assert (new.spkcache == 42).any()
        assert (new.spkcache_preds[..., 0] == 0.76).any()

    def test_clear_new_speech_in_a_saturated_cache(self):
        from sidon.model.mtsidon.sortformer_streaming import CompressionConfig, select_spkcache

        cfg = CompressionConfig()
        length = 10  # two groups with four examples and a silence slot apiece
        preds = torch.zeros(3, 16, 2)
        preds[:, :4, 0] = 0.999
        preds[:, 5:9, 1] = 0.999
        preds[:, length:, 0] = 0.76  # current speech loses against every historical example
        preds[1, 5:9, 1] = 0  # only one channel used in this batch element
        preds[2, length:, 1] = 0.9  # ambiguous overlapping speech
        original = preds.clone()
        legacy, silent = select_spkcache(preds, length, cfg)
        fresh, disabled = select_spkcache(preds, length, cfg, refresh=True)
        assert not (legacy[0] >= length).any()
        kept = fresh[0, ~disabled[0]]
        assert (kept >= length).sum() >= 2
        assert (kept < 4).sum() >= 2  # keep clear history for the active channel too
        assert ((5 <= kept) & (kept < 9)).any()  # the returning speaker is still represented
        assert torch.equal(fresh[1:], legacy[1:])
        assert torch.equal(disabled[1:], silent[1:])
        assert torch.equal(preds, original)


if __name__ == "__main__":
    unittest.main()
