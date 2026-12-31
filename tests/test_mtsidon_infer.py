"""MT-Sidon inference on CPU with a tiny random model: one pass for inputs of at most 120 s (detected speakers, a
known speaker count, one enrolled speaker), windows joined in the latent space for longer recordings, the release
format without the diarizer's weights, and the command line."""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialoguesidon2_fixtures import LATENT  # noqa: E402
from mtsidon_fixtures import (background_of, differ, layerdrop_draws, mixture_batch, pairs,  # noqa: E402
                              probabilities, save_checkpoint, sortformer_shape, stream_after, tiny_mtsidon,
                              write_nemo)

from sidon.dialoguesidon2.audio import extract_features  # noqa: E402
from sidon.dialoguesidon2.infer import prepare  # noqa: E402
from sidon.model.mtsidon.sortformer import Diarizer  # noqa: E402
from sidon.model.mtsidon.speaker_kernel import detected_activity, top_activity  # noqa: E402
from sidon.mtsidon import infer, release  # noqa: E402

SR = 24000
HOP = 480


def noise(samples: int, seed: int = 0, scale: float = 0.1) -> torch.Tensor:
    return scale * torch.randn(samples, generator=torch.Generator().manual_seed(seed))


def features(wave: torch.Tensor) -> tuple[dict, torch.Tensor]:
    """One recording [N] at 24 kHz -> its input features and length."""
    return extract_features(wave[None], torch.tensor([wave.numel()]), SR)


def restored(model, wave: torch.Tensor, target: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """The tracks [K, N] of one recording for given activities [K, T]: one model pass per speaker."""
    inputs, lengths = features(wave)
    return model.restore(inputs, lengths, target[None], background[None])[0]


def diarizer(model, *outputs: torch.Tensor):
    """The model's diarizer answering with `outputs` ([t10, n] each): the one with as many 10-ms rows as the input
    has (several inputs of different lengths can be told apart), else the first."""
    def speaker_probabilities(waveform, rate):
        rows = waveform.size(1) * 100 // rate
        return next((p for p in outputs if p.size(0) == rows), outputs[0])[None]

    return patch.object(model.diarizer, "speaker_probabilities", side_effect=speaker_probabilities)


class StubVerifier:
    """Stands in for the speaker verifier: it hands out the given embeddings in the order of the calls and keeps
    what it was asked to embed."""

    def __init__(self, *embeddings):
        self.embeddings = [torch.tensor(e) for e in embeddings]
        self.seen = []

    def embed(self, wave16: torch.Tensor) -> torch.Tensor:
        self.seen.append(wave16.clone())
        return self.embeddings[len(self.seen) - 1]


class OnePassTests(unittest.TestCase):
    """Inputs of at most 120 s: the diarizer once over the input, one model pass per speaker."""

    def setUp(self):
        torch.set_num_threads(2)
        self.model = tiny_mtsidon()
        self.wave = mixture_batch(seconds=(3.0,))["noisy_mixture"][0]

    def test_the_detected_speakers_come_in_order_of_arrival(self):
        # Channel 5 speaks 1.3 s from 0.2 s, channel 0 1.2 s from 1.0 s; channel 3 speaks 0.4 s only.
        p = probabilities(300, {5: [(20, 150, 0.9)], 0: [(100, 220, 0.8)], 3: [(200, 240, 0.9)]})
        with diarizer(self.model, p):
            tracks, nobody = infer.separate_window(self.model, self.wave)
        self.assertFalse(nobody)
        self.assertEqual((tuple(tracks.shape), tracks.dtype), ((2, 72000), torch.float32))
        at20 = pairs(p)
        target = at20[[5, 0]]
        background = torch.stack((background_of(at20, 5), background_of(at20, 0)))
        torch.testing.assert_close(tracks, restored(self.model, self.wave, target, background), rtol=1e-4, atol=1e-5)
        self.assertTrue(differ(tracks[0], tracks[1]))

    def test_a_speaker_needs_more_than_one_second_of_speech_to_be_restored(self):
        """A channel with exactly one second above 0.5 is a detected speaker for detected_activity (a score of
        exactly 0.5), but the one-pass path restores the speakers with more than that."""
        p = probabilities(300, {5: [(20, 150, 0.9)], 0: [(100, 200, 0.8)]})  # 1.3 s and exactly 1.0 s
        self.assertEqual(detected_activity(p, 150, return_channels=True)[3].tolist(), [5, 0])
        with self.subTest("next to another speaker"), diarizer(self.model, p):
            tracks, nobody = infer.separate_window(self.model, self.wave)
            self.assertEqual((tuple(tracks.shape), nobody), ((1, 72000), False))
        # Alone in the input, nobody has enough speech: the fallback restores the channel and raises the flag.
        with self.subTest("alone"), diarizer(self.model, probabilities(300, {0: [(100, 200, 0.8)]})):
            alone, nobody = infer.separate_window(self.model, self.wave)
            self.assertEqual((tuple(alone.shape), nobody), ((1, 72000), True))

    def test_when_nobody_is_detected_the_most_active_channel_is_restored_and_flagged(self):
        for p, channel in ((probabilities(300, {4: [(50, 130, 0.9)], 1: [(150, 200, 0.7)]}), 4),  # 0.8 s and 0.5 s
                           (probabilities(300, {6: [(0, 300, 0.3)], 2: [(0, 100, 0.2)]}), 6)):  # never above 0.5
            with diarizer(self.model, p):
                tracks, nobody = infer.separate_window(self.model, self.wave)
            self.assertTrue(nobody)
            self.assertEqual(tuple(tracks.shape), (1, 72000))
            at20 = pairs(p)
            expected = restored(self.model, self.wave, at20[[channel]], background_of(at20, channel)[None])
            torch.testing.assert_close(tracks, expected, rtol=1e-4, atol=1e-5)

    def test_a_known_speaker_count_takes_the_most_active_channels(self):
        p = probabilities(300, {5: [(20, 150, 0.9)], 0: [(100, 220, 0.8)], 3: [(200, 240, 0.9)]})
        with diarizer(self.model, p):
            three = infer.separate_known(self.model, self.wave, 3)
            one = infer.separate_known(self.model, self.wave, 1)
        self.assertEqual((tuple(three.shape), tuple(one.shape)), ((3, 72000), (1, 72000)))
        at20 = pairs(p)
        # The 0.4 s of channel 3 are a speaker when three are asked for; the most active one is channel 5.
        background = torch.stack([background_of(at20, c) for c in (5, 0, 3)])
        torch.testing.assert_close(three, restored(self.model, self.wave, at20[[5, 0, 3]], background),
                                   rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(one, three[:1], rtol=1e-4, atol=1e-5)
        target, background = top_activity(p[None], 3, 150)
        torch.testing.assert_close(three, restored(self.model, self.wave, target[0], background[0]), rtol=0, atol=0)

    def test_separate_prepares_the_audio_and_takes_one_pass_up_to_120_s(self):
        stereo = torch.stack((noise(32000, 1), noise(32000, 2)))  # 2 s at 16 kHz
        wave = prepare(stereo, 16000)[0]  # mono, a peak of 0.9, 24 kHz
        self.assertEqual(tuple(wave.shape), (48000,))
        p = probabilities(200, {1: [(0, 120, 0.9)], 7: [(60, 200, 0.9)]})
        with diarizer(self.model, p):
            out = infer.separate(self.model, stereo, 16000)
            expected, _ = infer.separate_window(self.model, wave)
            known = infer.separate(self.model, stereo, 16000, speakers=1)
            expected_known = infer.separate_known(self.model, wave, 1)
        self.assertEqual((tuple(out.shape), tuple(known.shape)), ((2, 48000), (1, 48000)))
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(known, expected_known, rtol=0, atol=0)

    def test_exactly_120_s_is_one_pass_and_one_sample_more_is_not(self):
        with patch.object(infer, "separate_window", return_value=(torch.zeros(1, 4), False)) as window, \
                patch.object(infer, "separate_known", return_value=torch.zeros(2, 4)) as known, \
                patch.object(infer, "diarize", return_value=torch.zeros(12000, 8)) as diarize, \
                patch.object(infer, "separate_recording", return_value=({}, [])) as recording:
            infer.separate(self.model, torch.zeros(120 * SR), SR)
            self.assertEqual((window.call_count, recording.call_count), (1, 0))
            self.assertEqual(window.call_args[0][1].numel(), 120 * SR)
            infer.separate(self.model, torch.zeros(120 * SR), SR, speakers=3)
            self.assertEqual((known.call_count, known.call_args[0][2]), (1, 3))
            out = infer.separate(self.model, torch.zeros(120 * SR + 1), SR)
            self.assertEqual((window.call_count, diarize.call_count, recording.call_count), (1, 1, 1))
            self.assertEqual(tuple(out.shape), (0, 120 * SR))  # nobody restored: no track, in whole frames
            # A known speaker count is for the one-pass path.
            with self.assertRaisesRegex(ValueError, "120"):
                infer.separate(self.model, torch.zeros(120 * SR + 1), SR, speakers=2)
            self.assertEqual((known.call_count, diarize.call_count), (1, 1))


class LevelMatchingTests(unittest.TestCase):
    """Optional matching of the summed separated tracks to the raw input level."""

    def test_scales_summed_tracks_to_the_reference_rms_and_keeps_balance(self):
        reference = noise(48000, seed=10, scale=0.04)
        tracks = torch.stack((noise(48000, seed=11, scale=0.01), noise(48000, seed=12, scale=0.02)))
        matched = infer.match_mixture_level(tracks, reference)

        def rms(x):
            return float(x.square().mean().sqrt())

        self.assertAlmostEqual(rms(matched.sum(0)), rms(reference), places=6)
        self.assertAlmostEqual(float(matched[0, 0] / tracks[0, 0]), float(matched[1, 0] / tracks[1, 0]),
                               places=5)
        zeros = torch.zeros_like(tracks)
        self.assertTrue(torch.equal(infer.match_mixture_level(zeros, reference), zeros))

    def test_separate_only_matches_the_level_when_requested(self):
        model = tiny_mtsidon()
        raw = noise(3 * SR, seed=4, scale=0.2)
        tracks = torch.stack((noise(3 * SR, seed=5, scale=0.01), noise(3 * SR, seed=6, scale=0.02)))
        with patch.object(infer, "separate_window", return_value=(tracks, False)):
            plain = infer.separate(model, raw, SR)
            matched = infer.separate(model, raw, SR, match_input_level=True)
        torch.testing.assert_close(plain, tracks, rtol=0, atol=0)
        torch.testing.assert_close(matched, infer.match_mixture_level(tracks, raw), rtol=0, atol=0)

    def test_level_matching_keeps_the_streaming_cache_option(self):
        model = tiny_mtsidon()
        raw = noise(121 * SR, seed=13, scale=0.1)
        tracks = torch.stack((noise(121 * SR, seed=14, scale=0.01), noise(121 * SR, seed=15, scale=0.02)))
        with patch.object(infer, "diarize", return_value=torch.zeros(12100, 8)) as diarize, \
                patch.object(infer, "separate_recording",
                             return_value=({0: tracks[0], 1: tracks[1]}, [(0.0, [0, 1])])), \
                patch.object(infer, "arrival_order", return_value=[0, 1]):
            out = infer.separate(model, raw, SR, refresh_cache=False, match_input_level=True)
        self.assertEqual(diarize.call_args.kwargs, {"refresh_cache": False})
        rms = lambda x: float(x.square().mean().sqrt())
        self.assertAlmostEqual(rms(out.sum(0)), rms(infer.reference_waveform(raw, SR)), places=5)

    def test_reference_is_raw_24k_mono_before_input_normalization(self):
        stereo = torch.stack((noise(32000, seed=7, scale=0.1), noise(32000, seed=8, scale=0.2)))
        reference = infer.reference_waveform(stereo, 16000)
        expected = torchaudio.functional.resample(stereo.mean(0), 16000, SR)
        self.assertEqual(tuple(reference.shape), (48000,))
        torch.testing.assert_close(reference, expected, rtol=0, atol=0)


class EnrollmentTests(unittest.TestCase):
    """One enrolled speaker: the enrollment is prepended at the diarizer's input and names the target's channel."""

    def setUp(self):
        torch.set_num_threads(2)
        self.model = tiny_mtsidon()
        self.wave = mixture_batch(seconds=(4.0,))["noisy_mixture"][0]  # 96,000 samples, 400 diarizer rows
        self.enrollment = noise(2 * 16000, seed=3)  # 2 s at 16 kHz: 48,000 samples at 24 kHz
        self.prefix = infer.anchor_prefix(48000)
        self.start = self.prefix // 240

    def joined(self, mixture_rows: int, others: dict) -> torch.Tensor:
        """Probabilities of [enrollment, silence, mixture]: channel 2 speaks over the enrollment and over the first
        mixture_rows 10-ms rows of the mixture; `others` are runs of other channels in the mixture's rows."""
        p = torch.full(((self.prefix + 96000) // 240, 8), 0.05)
        p[:200, 2] = 0.9
        p[self.start:self.start + mixture_rows, 2] = 0.95
        for channel, (a, b, value) in others.items():
            p[self.start + a:self.start + b, channel] = value
        return p

    def test_the_prefix_ends_on_the_diarizers_80_ms_frame(self):
        self.assertEqual((infer.DIARIZER_FRAME, infer.ANCHOR_GAP_S, infer.TEN_MS), (1920, 0.5, 240))
        for samples in (1, 7200, 7201, SR * 5, SR * 7 + 123):
            prefix = infer.anchor_prefix(samples)
            self.assertEqual(prefix % 1920, 0)
            self.assertGreaterEqual(prefix, samples + 12000)  # the enrollment and 0.5 s of silence
            self.assertLess(prefix, samples + 12000 + 1920)  # rounded up, by less than a frame
        self.assertEqual(infer.anchor_prefix(7200), 19200)  # already on the grid: nothing added
        self.assertEqual(infer.anchor_prefix(7201), 19200 + 1920)
        self.assertEqual(self.prefix, 61440)

    def test_the_anchored_channel_is_the_one_most_active_over_the_enrollment(self):
        enrollment, mixture = SR * 3, SR * 4
        prefix = infer.anchor_prefix(enrollment)
        start = prefix // 240
        p = torch.full(((prefix + mixture) // 240, 4), 0.05)
        p[:300, 2] = 0.9  # the enrollment's speaker is channel 2
        p[start:start + 200, 2] = 0.95  # 2 s of the target at the mixture's start
        p[start + 200:start + 400, 0] = 0.9  # 2 s of another speaker after it
        p[start:start + 400, 1] = 0.3  # a channel that speaks under the whole mixture
        p[300:start, 1] = 0.99  # and loud in the silence after the enrollment: neither counts
        target, background, record = infer.anchored_activity(p, enrollment, prefix, mixture, 200)
        self.assertEqual(set(record), {"channel", "enrollment_activity", "target_seconds"})
        self.assertEqual(record["channel"], 2)
        self.assertAlmostEqual(record["enrollment_activity"], 0.9, places=5)
        self.assertAlmostEqual(record["target_seconds"], 2.0, places=5)
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((200,), (200,)))
        # The activities are the mixture's rows only, at 20 ms: the target's channel and the maximum of the others.
        at20 = pairs(p[start:start + 400])
        torch.testing.assert_close(target, at20[2], rtol=0, atol=0)
        torch.testing.assert_close(background, background_of(at20, 2), rtol=0, atol=0)
        torch.testing.assert_close(target, torch.cat((torch.full((100,), 0.95), torch.full((100,), 0.05))))
        torch.testing.assert_close(background, torch.cat((torch.full((100,), 0.3), torch.full((100,), 0.9))))
        # Frames are cut or padded with the last value, as for every activity.
        target, background, _ = infer.anchored_activity(p, enrollment, prefix, mixture, 210)
        torch.testing.assert_close(target[200:], torch.full((10,), 0.05))
        torch.testing.assert_close(background[200:], torch.full((10,), 0.9))
        self.assertEqual(tuple(infer.anchored_activity(p, enrollment, prefix, mixture, 150)[0].shape), (150,))
        # A single channel has no background.
        target, background, record = infer.anchored_activity(p[:, 2:3], enrollment, prefix, mixture, 200)
        self.assertEqual((record["channel"], float(background.abs().sum())), (0, 0.0))
        torch.testing.assert_close(target, at20[2])

    def test_anchor_mode_restores_the_enrollments_channel_over_the_mixture(self):
        p = self.joined(200, {0: (200, 400, 0.9)})  # 2 s of the target, then 2 s of another speaker
        seen = []

        def speaker_probabilities(waveform, rate):
            seen.append((waveform.clone(), rate))
            return p[None]

        verifier = StubVerifier()  # not asked in this mode
        with patch.object(self.model.diarizer, "speaker_probabilities", side_effect=speaker_probabilities):
            track, record = infer.extract_target(self.model, self.wave, self.enrollment, 16000, verifier)
        self.assertEqual(record["mode"], "anchor")
        self.assertEqual(record["channel"], 2)
        self.assertAlmostEqual(record["target_seconds"], 2.0, places=5)
        self.assertAlmostEqual(record["enrollment_activity"], 0.9, places=5)
        self.assertEqual(verifier.seen, [])
        # The diarizer's input: the enrollment (mono, a peak of 0.9, 24 kHz), silence up to the prefix, the mixture.
        ((joined, rate),) = seen
        anchor = prepare(self.enrollment, 16000)[0]
        self.assertEqual((rate, tuple(joined.shape), anchor.numel()), (24000, (1, self.prefix + 96000), 48000))
        torch.testing.assert_close(joined[0, :48000], anchor, rtol=0, atol=0)
        self.assertEqual(float(joined[0, 48000:self.prefix].abs().sum()), 0.0)
        torch.testing.assert_close(joined[0, self.prefix:], self.wave, rtol=0, atol=0)
        # The track: one pass with the channel's activity over the mixture and the other channels as background.
        at20 = pairs(p[self.start:self.start + 400])
        expected = restored(self.model, self.wave, at20[[2]], background_of(at20, 2)[None])[0]
        self.assertEqual(tuple(track.shape), (96000,))
        torch.testing.assert_close(track, expected, rtol=1e-4, atol=1e-5)

    def test_under_one_second_of_the_anchored_channel_the_track_is_selected_by_the_verifier(self):
        """0.98 s of the enrollment's channel in the mixture: the detected speakers (channels 0 and 5) are restored
        and the one whose embedding is closest to the enrollment's is returned."""
        p = self.joined(98, {0: (100, 300, 0.9), 5: (250, 400, 0.8)})
        mixture_rows = p[self.start:]
        self.assertEqual(mixture_rows.size(0), 400)
        verifier = StubVerifier([1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.8, 0.0, 0.6])  # the enrollment, then the tracks
        with diarizer(self.model, p, mixture_rows):
            track, record = infer.extract_target(self.model, self.wave, self.enrollment, 16000, verifier)
            tracks, nobody = infer.separate_window(self.model, self.wave)
        self.assertEqual((tuple(tracks.shape), nobody), ((2, 96000), False))
        self.assertEqual(record["mode"], "select")
        self.assertEqual((record["choice"], record["nobody_detected"]), (1, False))
        self.assertEqual(len(record["cosines"]), 2)
        self.assertAlmostEqual(record["cosines"][0], 0.6, places=5)
        self.assertAlmostEqual(record["cosines"][1], 0.8, places=5)
        # The anchor's record is kept: why the anchor was not used.
        self.assertEqual(record["channel"], 2)
        self.assertAlmostEqual(record["target_seconds"], 0.98, places=5)
        torch.testing.assert_close(track, tracks[1], rtol=0, atol=0)
        # The verifier embeds the enrollment as read (16 kHz) and each track at 16 kHz.
        self.assertEqual([tuple(w.shape) for w in verifier.seen], [(32000,), (64000,), (64000,)])
        torch.testing.assert_close(verifier.seen[0], self.enrollment, rtol=0, atol=0)
        torch.testing.assert_close(verifier.seen[2], torchaudio.functional.resample(tracks[1], 24000, 16000))

    def test_one_second_of_the_anchored_channel_is_enough_for_the_anchor(self):
        for rows, mode in ((100, "anchor"), (98, "select")):
            p = self.joined(rows, {0: (150, 400, 0.9)})
            verifier = StubVerifier([1.0, 0.0], [0.0, 1.0])
            with diarizer(self.model, p, p[self.start:]):
                _, record = infer.extract_target(self.model, self.wave, self.enrollment, 16000, verifier)
            self.assertEqual(record["mode"], mode, rows)
            self.assertAlmostEqual(record["target_seconds"], rows / 100, places=5)
            self.assertEqual(len(verifier.seen), 0 if mode == "anchor" else 2)

    def test_the_enrollment_is_cut_to_20_s_at_the_diarizer(self):
        enrollment = noise(21 * 16000, seed=4)
        prefix = infer.anchor_prefix(20 * SR)
        p = torch.zeros((prefix + 96000) // 240, 8)
        p[:2000, 1] = 0.9
        p[prefix // 240:prefix // 240 + 150, 1] = 0.9
        seen = []

        def speaker_probabilities(waveform, rate):
            seen.append(tuple(waveform.shape))
            return p[None]

        with patch.object(self.model.diarizer, "speaker_probabilities", side_effect=speaker_probabilities):
            track, record = infer.extract_target(self.model, self.wave, enrollment, 16000, StubVerifier())
        self.assertEqual(seen, [(1, prefix + 96000)])
        self.assertEqual((record["mode"], record["channel"], tuple(track.shape)), ("anchor", 1, (96000,)))

    def test_selection_takes_the_track_closest_to_the_enrollment(self):
        p = probabilities(400, {0: [(100, 300, 0.9)], 5: [(250, 400, 0.8)]})
        enrollment = noise(8000, seed=5)  # 1 s at 8 kHz
        verifier = StubVerifier([0.0, 1.0], [0.0, 1.0], [1.0, 0.0])
        with diarizer(self.model, p):
            track, record = infer.select_target(self.model, self.wave, enrollment, 8000, verifier)
            tracks, _ = infer.separate_window(self.model, self.wave)
        self.assertEqual(record, {"mode": "select", "cosines": [1.0, 0.0], "choice": 0, "nobody_detected": False})
        torch.testing.assert_close(track, tracks[0], rtol=0, atol=0)
        self.assertEqual(tuple(verifier.seen[0].shape), (16000,))  # the enrollment at the verifier's 16 kHz
        torch.testing.assert_close(verifier.seen[0], torchaudio.functional.resample(enrollment, 8000, 16000))
        # Nobody detected: the one fallback track is the choice, and the record says so.
        verifier = StubVerifier([0.0, 1.0], [0.6, 0.8])
        with diarizer(self.model, torch.zeros(400, 8)):
            track, record = infer.select_target(self.model, self.wave, enrollment, 8000, verifier)
        self.assertEqual((record["choice"], record["nobody_detected"], len(record["cosines"])), (0, True, 1))
        self.assertEqual(tuple(track.shape), (96000,))


class LongFormTests(unittest.TestCase):
    """Recordings of any length: windows on the frame grid, joined per channel in the latent space."""

    def setUp(self):
        torch.set_num_threads(2)

    def test_windows_start_on_frames_and_the_last_ends_at_the_recordings_end(self):
        self.assertEqual(infer.plan_windows(100.0), [0.0, 30.0, 60.0, 70.0])
        self.assertEqual(infer.plan_windows(100.0, hop_s=25.0), [0.0, 25.0, 50.0, 70.0])
        self.assertEqual(infer.plan_windows(60.0), [0.0, 30.0])
        self.assertEqual(infer.plan_windows(7.0, window_s=3.0, hop_s=2.0), [0.0, 2.0, 4.0])
        odd = infer.plan_windows(93.33)
        self.assertEqual(odd[:3], [0.0, 30.0, 60.0])
        self.assertAlmostEqual(odd[-1] + 30.0, 93.32, places=6)  # the last whole 20-ms frame
        self.assertTrue(all(abs(start * 50 - round(start * 50)) < 1e-9 for start in odd))
        # Up to one window: one window at the start.
        for duration in (1.0, 20.0, 30.0):
            self.assertEqual(infer.plan_windows(duration), [0.0])

    def test_the_last_window_ends_at_the_end_of_every_recording_of_whole_frames(self):
        """separate_recording cuts a recording to whole 20-ms frames; whatever their number, the windows must cover
        the last one (a frame without a window is replaced by silence)."""
        uncovered = []
        for frames in range(1501, 1701):
            duration = frames * HOP / SR  # as separate_recording computes it
            starts = [round(start * 50) for start in infer.plan_windows(duration)]
            self.assertEqual(starts[0], 0)
            if starts[-1] + 1500 != frames:
                uncovered.append(frames)
        self.assertEqual(uncovered, [], "frame counts whose last window ends before the recording's last frame")

    def test_windows_are_joined_at_the_middles_of_their_overlaps(self):
        """Windows of 10 frames at 0, 10 and 14 over 24 frames, as the plan moves the last window back: the last
        two share frames 14 to 19, and frame 17 is the first of the last window's share."""
        model = tiny_mtsidon()
        generator = torch.Generator().manual_seed(0)
        a, b, c = (torch.randn(2, 10, LATENT, generator=generator) for _ in range(3))
        windows = [(0, [6, 1], a), (10, [1, 6], b), (14, [6, 1], c)]  # a window's rows are in its own order
        with patch.object(infer, "silence_latent", side_effect=AssertionError("every frame is covered")):
            out = infer.join_windows(model, windows, 24)
        self.assertEqual(sorted(out), [1, 6])
        self.assertEqual(tuple(out[6].shape), (24, LATENT))
        torch.testing.assert_close(out[6], torch.cat((a[0], b[1, :7], c[0, 3:])), rtol=0, atol=0)
        torch.testing.assert_close(out[1], torch.cat((a[1], b[0, :7], c[1, 3:])), rtol=0, atol=0)

    def test_frames_nobody_restored_take_the_silence_latent(self):
        """Windows of 10 frames at 0 and 6 over 20 frames. Channel 3 is in both: the first owns the frames under 8.
        Channel 1 is absent from the second: its frames 8 and 9 stay the first window's, and the rest is silence.
        The last four frames have no window."""
        model = tiny_mtsidon()
        generator = torch.Generator().manual_seed(0)
        a, b = torch.randn(2, 10, LATENT, generator=generator), torch.randn(1, 10, LATENT, generator=generator)
        silence = infer.silence_latent(model)
        out = infer.join_windows(model, [(0, [1, 3], a), (6, [3], b)], 20)
        self.assertEqual(sorted(out), [1, 3])
        torch.testing.assert_close(out[3], torch.cat((a[1, :8], b[0, 2:], silence[None].expand(4, -1))),
                                   rtol=0, atol=0)
        torch.testing.assert_close(out[1], torch.cat((a[0], silence[None].expand(10, -1))), rtol=0, atol=0)
        # A window without speakers leaves its share to silence; no speaker at all gives no channel.
        with patch.object(infer, "silence_latent", return_value=torch.full((LATENT,), 0.25)) as computed:
            out = infer.join_windows(model, [(0, [2, 4], a), (10, [], None)], 20)
            self.assertEqual(computed.call_count, 1)  # once for the two channels
            self.assertEqual(infer.join_windows(model, [(0, [], None), (10, [], None)], 20), {})
        for row, channel in enumerate((2, 4)):
            torch.testing.assert_close(out[channel], torch.cat((a[row], torch.full((10, LATENT), 0.25))),
                                       rtol=0, atol=0)

    def test_the_silence_latent_is_repeatable_whatever_the_global_stream(self):
        """Its posterior draws are seeded. The only global random numbers taken are the w2v-BERT encoder's own, one
        per layer and pass (layerdrop_draws)."""
        model = tiny_mtsidon()
        torch.manual_seed(0)
        state = torch.get_rng_state()
        with layerdrop_draws(model) as draws:
            first = infer.silence_latent(model)
        self.assertEqual(sum(draws), 2)  # one pass of the SSL-VAE's two-layer encoder
        self.assertTrue(torch.equal(torch.get_rng_state(), stream_after(state, sum(draws))))
        torch.manual_seed(123)
        again = infer.silence_latent(model)
        self.assertEqual(tuple(first.shape), (LATENT,))
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertTrue(torch.equal(first, again))
        # A posterior draw, not the mean: another seed of the draws gives another latent.
        with patch.object(infer, "SILENCE_SECONDS", 11):
            self.assertFalse(torch.equal(infer.silence_latent(model), first))

    def test_decoding_in_pieces_equals_one_decode(self):
        model = tiny_mtsidon()
        latent = torch.randn(230, LATENT, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            whole = model.vae.decoder(model.vae.decoder_input(latent)[None].transpose(1, 2)).squeeze(1)[0]
        self.assertLessEqual(abs(whole.numel() - 230 * HOP), HOP)
        pieces = infer.decode_latent(model, latent, chunk=40, context=25)
        self.assertEqual(pieces.numel(), 230 * HOP)
        size = min(whole.numel(), pieces.numel())
        torch.testing.assert_close(pieces[:size], whole[:size], rtol=1e-4, atol=1e-5)
        # Without context the pieces' ends differ: the comparison above depends on it.
        bare = infer.decode_latent(model, latent, chunk=40, context=0)
        self.assertTrue(differ(bare[:size], whole[:size]))
        # One piece is the plain decode.
        torch.testing.assert_close(infer.decode_latent(model, latent)[:size], whole[:size], rtol=1e-4, atol=1e-5)

    def test_the_diarizer_streams_the_recording_at_16_khz_with_a_peak_of_0_9(self):
        model = tiny_mtsidon()
        wave = noise(3 * SR, scale=0.05)
        seen = []

        def stream(sortformer, wave16, *, sc):
            seen.append((sortformer, wave16.clone(), sc.refresh_cache))
            return torch.full((300, 4), 0.25, dtype=torch.float64)

        with patch("sidon.model.mtsidon.sortformer_streaming.stream_probabilities", side_effect=stream):
            p = infer.diarize(model, wave, SR)
            infer.diarize(model, wave, SR, refresh_cache=False)
        self.assertEqual((tuple(p.shape), p.dtype), ((300, 4), torch.float32))
        self.assertEqual([item[2] for item in seen], [True, False])
        sortformer, wave16, _ = seen[0]
        self.assertIs(sortformer, model.diarizer.sortformer)
        self.assertEqual(tuple(wave16.shape), (48000,))
        self.assertAlmostEqual(float(wave16.abs().max()), 0.9, places=5)
        resampled = torchaudio.functional.resample(wave, SR, 16000)
        torch.testing.assert_close(wave16, resampled / resampled.abs().max() * 0.9)
        # The model's own tiny diarizer: one row per 10 ms, and silence is not divided by its peak.
        p = infer.diarize(model, wave, SR)
        self.assertEqual(tuple(p.shape), (300, 4))
        self.assertTrue(bool(((p >= 0) & (p <= 1)).all()))
        self.assertTrue(bool(torch.isfinite(infer.diarize(model, torch.zeros(SR), SR)).all()))

    def test_each_window_restores_its_detected_speakers_on_its_slice_of_the_probabilities(self):
        model = tiny_mtsidon()
        wave = noise(3 * SR, seed=1)
        # Channel 4 speaks in the first 1.5 s, channel 2 from 1.2 s on: 2-s windows at 0 and 1 s.
        p = probabilities(300, {4: [(0, 150, 0.9)], 2: [(120, 300, 0.9)]})
        windows = infer.window_latents(model, wave, p, [0.0, 1.0], window_s=2.0)
        self.assertEqual([(start, channels) for start, channels, _ in windows], [(0, [4]), (50, [2])])
        for (_, channels, latent), (a, rows) in zip(windows, ((0, p[:200]), (SR, p[100:]))):
            self.assertEqual(tuple(latent.shape), (1, 100, LATENT))
            piece = wave[a:a + 2 * SR]
            inputs, _ = features(piece / piece.abs().max() * 0.9)  # each window at a peak of 0.9
            target, background, _ = detected_activity(rows, 100)
            expected, _ = model.predict_latents(inputs, target[None], background[None])
            torch.testing.assert_close(latent, expected[0], rtol=1e-4, atol=1e-5)
        # A window where nobody is detected holds no latent.
        self.assertEqual(infer.window_latents(model, wave, torch.zeros(300, 8), [0.0, 1.0], window_s=2.0),
                         [(0, [], None), (50, [], None)])

    def test_a_recording_longer_than_one_window(self):
        """70 s: windows at 0, 30 and 40 s. Channel 5 speaks in the first window only, channel 2 from 25 s to the
        end, channel 1 from 41 to 50 s. Every track is the whole recording, the windows' restorations joined at
        30 s and at 50 s (the middle of the last two windows' overlap) and silence where no window has the
        channel."""
        model = tiny_mtsidon()
        wave = noise(70 * SR + 100, seed=2)  # the 100 samples after the last whole frame are dropped
        # Another level every 10 s: the input features are normalized over each window, so two windows restore
        # the seconds they share differently, and the comparisons below show which window a frame is taken from.
        wave[:70 * SR] *= torch.tensor([1.0, 0.2, 1.0, 0.1, 0.5, 0.5, 2.0]).repeat_interleave(10 * SR)
        p = probabilities(7000, {5: [(100, 2800, 0.9)], 2: [(2500, 7000, 0.8)], 1: [(4100, 5000, 0.9)]})
        tracks, windows = infer.separate_recording(model, wave, p)
        self.assertEqual(windows, [(0.0, [5, 2]), (30.0, [2, 1]), (40.0, [2, 1])])
        self.assertEqual(sorted(tracks), [1, 2, 5])
        self.assertTrue(all(tuple(track.shape) == (70 * SR,) for track in tracks.values()))
        self.assertTrue(all(bool(torch.isfinite(track).all()) for track in tracks.values()))

        def window(index: int) -> torch.Tensor:
            """The one-pass restoration of a window: its 30 s at a peak of 0.9, its detected speakers."""
            a, rows = int(windows[index][0]) * SR, int(windows[index][0]) * 100
            piece = wave[a:a + 30 * SR]
            target, background, _ = detected_activity(p[rows:rows + 3000], 1500)
            return restored(model, piece / piece.abs().max() * 0.9, target, background)

        def frames(track: torch.Tensor, first: int, end: int) -> torch.Tensor:
            return track[first * HOP:end * HOP]

        # Compared 30 frames inside each share: the decoder reads about 11 frames on both sides.
        first, second, third = window(0), window(1), window(2)
        torch.testing.assert_close(frames(tracks[5], 0, 1470), frames(first[0], 0, 1470), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(frames(tracks[2], 0, 1470), frames(first[1], 0, 1470), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(frames(tracks[2], 1530, 2470), frames(second[0], 30, 970), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(frames(tracks[1], 1530, 2470), frames(second[1], 30, 970), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(frames(tracks[2], 2530, 3470), frames(third[0], 530, 1470), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(frames(tracks[1], 2530, 3470), frames(third[1], 530, 1470), rtol=1e-4, atol=1e-4)
        # The two windows differ over their overlap, so the boundary at 50 s is what the comparison shows.
        self.assertTrue(differ(frames(second[0], 1030, 1470), frames(third[0], 530, 970)))
        # Outside its windows a channel is the decoded silence latent: channel 5 after 30 s, channel 1 before.
        silence = infer.decode_latent(model, infer.silence_latent(model)[None].expand(200, -1))
        for channel, start in ((5, 1600), (5, 3300), (1, 100), (1, 1300)):
            torch.testing.assert_close(frames(tracks[channel], start, start + 100), frames(silence, 50, 150),
                                       rtol=1e-4, atol=1e-4)
        self.assertTrue(differ(frames(tracks[5], 100, 200), frames(silence, 50, 150)))
        with self.assertRaisesRegex(ValueError, "1 s"):
            infer.separate_recording(model, wave[:SR - 1], p)

    def test_separate_takes_the_long_path_over_120_s_with_the_speakers_in_order_of_arrival(self):
        model = tiny_mtsidon()
        wave = noise(121 * SR, seed=3)
        # Channel 5 arrives at 1 s, channel 2 at 40 s; channel 7 never speaks a second within a window.
        p = probabilities(12100, {5: [(100, 5000, 0.9)], 2: [(4000, 12100, 0.8)], 7: [(50, 110, 0.9)]})
        recorded = {}
        separate_recording = infer.separate_recording

        def record(*args, **kwargs):
            recorded["tracks"], recorded["windows"] = separate_recording(*args, **kwargs)
            return recorded["tracks"], recorded["windows"]

        with patch("sidon.model.mtsidon.sortformer_streaming.stream_probabilities", return_value=p) as stream, \
                patch.object(infer, "separate_recording", side_effect=record):
            out = infer.separate(model, wave, SR)
        self.assertEqual(stream.call_count, 1)  # one pass of the diarizer names the speakers for every window
        self.assertEqual(tuple(out.shape), (2, 121 * SR))
        self.assertEqual([start for start, _ in recorded["windows"]], [0.0, 30.0, 60.0, 90.0, 91.0])
        self.assertEqual([channels for _, channels in recorded["windows"]], [[5], [5, 2], [2], [2], [2]])
        torch.testing.assert_close(out[0], recorded["tracks"][5], rtol=0, atol=0)
        torch.testing.assert_close(out[1], recorded["tracks"][2], rtol=0, atol=0)
        # Nobody detected in any window: no track.
        with patch("sidon.model.mtsidon.sortformer_streaming.stream_probabilities", return_value=torch.zeros(12100, 8)):
            self.assertEqual(tuple(infer.separate(model, wave, SR).shape), (0, 121 * SR))

    def test_channels_are_ordered_by_their_first_frame_above_one_half(self):
        p = probabilities(100, {7: [(10, 20, 0.9)], 2: [(30, 90, 0.6)], 5: [(0, 100, 0.5)], 4: [(30, 40, 0.7)]})
        self.assertEqual(infer.arrival_order(p, [2, 4, 5, 7]), [7, 2, 4, 5])  # ties by channel; never above: last
        self.assertEqual(infer.arrival_order(p, [5, 2]), [2, 5])
        self.assertEqual(infer.arrival_order(p, []), [])


class ReleaseTests(unittest.TestCase):
    """A release holds every weight but the diarizer's, which come from the .nemo file."""

    def setUp(self):
        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.nemo = self.root / "diarizer.nemo"
        self.sortformer = write_nemo(self.nemo, seed=1)
        self.model = tiny_mtsidon(seed=3)
        release.load_diarizer_weights(self.model, self.nemo)

    def assert_same_weights(self, model, expected):
        state, expected = model.state_dict(), expected.state_dict()
        self.assertEqual(set(state), set(expected))
        for key, value in state.items():
            self.assertTrue(torch.equal(value, expected[key]), key)

    def test_the_diarizer_file_gives_the_diarizers_weights(self):
        built = tiny_mtsidon(seed=3)  # the diarizer of a build from the shape: seeded random weights
        state = self.model.diarizer.sortformer.state_dict()
        for key, value in self.sortformer.state_dict().items():
            self.assertTrue(torch.equal(state[key], value), key)
        different = [key for key, value in built.diarizer.sortformer.state_dict().items()
                     if not torch.equal(value, state[key])]
        self.assertGreater(len(different), 10)
        self.assertTrue(all(not p.requires_grad for p in self.model.diarizer.parameters()))
        self.assertFalse(self.model.diarizer.sortformer.training)
        # Nothing else changes.
        for name in ("conditioner", "kernels", "readout", "vae"):
            self.assert_same_weights(getattr(self.model, name), getattr(built, name))
        # A diarizer of another shape is not this model's.
        other = self.root / "other.nemo"
        write_nemo(other, n_layers=3)
        with self.assertRaisesRegex(ValueError, "not the diarizer"):
            release.load_diarizer_weights(self.model, other)

    def test_a_release_leaves_the_diarizers_weights_out_and_reloads_every_tensor(self):
        from safetensors.torch import load_file

        model = self.model
        model.cfg["vae_checkpoint"], model.cfg["statistics_path"] = "stage/vae.ckpt", "stage/statistics.pt"
        model.cfg["diarizer"]["checkpoint"] = "stage/diarizer.nemo"
        directory = release.save_release(model, self.root / "release", global_step=7)
        self.assertEqual(sorted(path.name for path in directory.iterdir()), ["config.json", "model.safetensors"])
        state = load_file(str(directory / "model.safetensors"))
        self.assertEqual(set(state), {key for key in model.state_dict() if not key.startswith("diarizer.")})
        self.assertTrue(any(key.startswith("diarizer.") for key in model.state_dict()))
        # The config: no local path, and the diarizer's shape to rebuild it.
        text = (directory / "config.json").read_text()
        self.assertNotIn("stage/", text)
        config = json.loads(text)
        self.assertEqual((config["format"], config["version"], config["global_step"]), ("mtsidon", 1, 7))
        self.assertIsNone(config["cfg"]["vae_checkpoint"])
        self.assertIsNone(config["cfg"]["statistics_path"])
        self.assertEqual(config["cfg"]["diarizer"], {"checkpoint": None, "sortformer": sortformer_shape()})
        self.assertEqual(model.cfg["diarizer"]["checkpoint"], "stage/diarizer.nemo")  # the model's own is kept
        with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("hub used")), \
                patch("transformers.Wav2Vec2BertModel.from_pretrained", side_effect=AssertionError("hub used")):
            reloaded = release.load_release(directory, diarizer=self.nemo)
        self.assertFalse(reloaded.training)
        self.assert_same_weights(reloaded, model)
        wave = mixture_batch(seconds=(2.0,))["noisy_mixture"][0]
        torch.testing.assert_close(infer.separate_known(reloaded, wave, 2), infer.separate_known(model.eval(), wave, 2),
                                   rtol=0, atol=0)

    def test_the_diarizer_file_is_the_given_one_the_releases_or_the_hubs(self):
        directory = release.save_release(self.model, self.root / "release")
        self.assertEqual(release.diarizer_file(directory, self.nemo), self.nemo)
        with patch("huggingface_hub.hf_hub_download", return_value="cache/diarizer.nemo") as hub:
            self.assertEqual(release.diarizer_file(directory), Path("cache/diarizer.nemo"))
            self.assertEqual(release.diarizer_file(), Path("cache/diarizer.nemo"))
            self.assertEqual(hub.call_count, 2)
            self.assertEqual(hub.call_args[0], ("nvidia/Nemotron-3-Diarization", "Nemotron-3-Diarization.nemo"))
            shutil.copy(self.nemo, directory / "Nemotron-3-Diarization.nemo")
            self.assertEqual(release.diarizer_file(directory), directory / "Nemotron-3-Diarization.nemo")
            self.assertEqual(release.diarizer_file(directory, self.nemo), self.nemo)  # the given one comes first
            self.assertEqual(hub.call_count, 2)
        # With the file next to the weights the release loads by itself.
        with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("hub used")):
            self.assert_same_weights(release.load_release(directory), self.model)

    def test_another_format_or_other_tensors_are_refused(self):
        from safetensors.torch import load_file, save_file

        directory = release.save_release(self.model, self.root / "release")
        config = json.loads((directory / "config.json").read_text())
        for change in ({"format": "another-model"}, {"version": 2}):
            (directory / "config.json").write_text(json.dumps({**config, **change}))
            with self.assertRaisesRegex(ValueError, "not an MT-Sidon release"):
                release.load_release(directory, diarizer=self.nemo)
        (directory / "config.json").write_text(json.dumps(config))
        # Copies: the loaded tensors can be views of the file, which is rewritten below.
        state = {key: value.clone() for key, value in load_file(str(directory / "model.safetensors")).items()}
        readout = [key for key in state if key.startswith("readout.")]
        self.assertGreater(len(readout), 0)
        for missing, extra in ((readout[-1], None), (None, "readout.extra"), (None, "diarizer.extra")):
            changed = {key: value for key, value in state.items() if key != missing}
            if extra:
                changed[extra] = torch.zeros(1)
            save_file(changed, str(directory / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                release.load_release(directory, diarizer=self.nemo)
        save_file(state, str(directory / "model.safetensors"))
        # The diarizer must be the one the model was trained with: here, of the same shape.
        other = self.root / "other.nemo"
        write_nemo(other, n_layers=3)
        with self.assertRaisesRegex(ValueError, "not the diarizer"):
            release.load_release(directory, diarizer=other)
        self.assert_same_weights(release.load_release(directory, diarizer=self.nemo), self.model)

    def test_the_attention_backend_can_be_named_at_loading(self):
        directory = release.save_release(self.model, self.root / "release")
        self.assertNotIn("ssl_attention", json.loads((directory / "config.json").read_text())["cfg"])
        loaded = release.load_release(directory, diarizer=self.nemo, ssl_attention="relative_key")
        self.assertEqual(loaded.cfg["ssl_attention"], "relative_key")
        self.assert_same_weights(loaded, self.model)
        with self.assertRaisesRegex(ValueError, "ssl_attention"):
            release.load_release(directory, diarizer=self.nemo, ssl_attention="another")

    def test_a_model_loads_from_a_release_directory_or_a_training_checkpoint(self):
        directory = release.save_release(self.model, self.root / "release")
        checkpoint = save_checkpoint(self.model, self.root / "final.ckpt", global_step=11)
        with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("hub used")):
            from_release = release.load_model(directory, "cpu", self.nemo)
            from_checkpoint = release.load_model(checkpoint)  # holds the diarizer's weights: no file is read
        for loaded in (from_release, from_checkpoint):
            self.assertFalse(loaded.training)
            self.assert_same_weights(loaded, self.model)

    def test_the_release_command_writes_a_release_that_reloads_to_the_checkpoint(self):
        checkpoint = save_checkpoint(self.model, self.root / "final.ckpt", global_step=11)
        out = self.root / "release"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            release.main(["--checkpoint", str(checkpoint), "--out", str(out), "--diarizer", str(self.nemo)])
        self.assertIn("global step 11", printed.getvalue())
        self.assertEqual(json.loads((out / "config.json").read_text())["global_step"], 11)
        self.assert_same_weights(release.load_release(out, diarizer=self.nemo), self.model)
        # A directory with files is not overwritten.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            release.main(["--checkpoint", str(checkpoint), "--out", str(out), "--diarizer", str(self.nemo)])
        # A diarizer file with other weights than the checkpoint's does not pass the reload check.
        other = self.root / "other.nemo"
        write_nemo(other, seed=2)
        with self.assertRaisesRegex(RuntimeError, "does not reload"):
            release.main(["--checkpoint", str(checkpoint), "--out", str(self.root / "second"), "--diarizer",
                          str(other)])


class CommandLineTests(unittest.TestCase):
    """python -m sidon.mtsidon.infer on a release directory that holds the diarizer's file."""

    def setUp(self):
        import soundfile

        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.release = self.root / "release"
        model = tiny_mtsidon(seed=3)
        release.save_release(model, self.release)
        write_nemo(self.release / release.DIARIZER_FILE, seed=1)
        self.wav = self.root / "talk.wav"
        stereo = torch.stack((noise(32000, 1), noise(32000, 2)))  # 2 s at 16 kHz, two channels
        soundfile.write(str(self.wav), stereo.T.numpy(), 16000)
        self.enrollment = self.root / "enrollment.wav"
        soundfile.write(str(self.enrollment), noise(24000, 3).numpy(), 16000)  # 1.5 s at 16 kHz
        self.out = self.root / "out"

    def run_main(self, *options: str) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            infer.main(["--model", str(self.release), "--output-dir", str(self.out), "--device", "cpu", *options,
                        str(self.wav)])
        return printed.getvalue()

    def written(self) -> dict[str, torch.Tensor]:
        import soundfile

        tracks = {}
        for path in sorted(self.out.iterdir()):
            data, rate = soundfile.read(str(path), dtype="float32")
            self.assertEqual((rate, data.ndim), (24000, 1), path.name)
            tracks[path.name] = torch.from_numpy(data)
        return tracks

    def test_a_known_speaker_count_writes_one_24_khz_file_per_speaker(self):
        printed = self.run_main("--speakers", "2")  # the model's own diarizer: its two most active channels
        tracks = self.written()
        self.assertEqual(sorted(tracks), ["talk_speaker1.wav", "talk_speaker2.wav"])
        self.assertIn("2 speaker(s)", printed)
        self.assertIn("(2.00 s)", printed)
        wave, rate = torchaudio.load(str(self.wav))
        expected = infer.separate(release.load_release(self.release), wave, rate, 2)
        self.assertEqual(tuple(expected.shape), (2, 48000))
        for track, reference in zip(tracks.values(), expected):
            torch.testing.assert_close(track, reference, rtol=0, atol=1e-4)

    def test_by_default_the_detected_speakers_are_written(self):
        p = probabilities(200, {6: [(0, 130, 0.9)], 1: [(40, 150, 0.9)], 3: [(80, 200, 0.9)]})
        with patch.object(Diarizer, "speaker_probabilities", lambda self, waveform, rate: p[None]):
            printed = self.run_main()
            wave, rate = torchaudio.load(str(self.wav))
            expected = infer.separate(release.load_release(self.release), wave, rate)
        tracks = self.written()
        self.assertEqual(sorted(tracks), ["talk_speaker1.wav", "talk_speaker2.wav", "talk_speaker3.wav"])
        self.assertIn("3 speaker(s)", printed)
        for track, reference in zip(tracks.values(), expected):
            self.assertEqual(tuple(track.shape), (48000,))
            torch.testing.assert_close(track, reference, rtol=0, atol=1e-4)

    def test_the_input_level_can_be_matched(self):
        self.run_main("--speakers", "2", "--match-input-level")
        tracks = self.written()
        wave, rate = torchaudio.load(str(self.wav))
        expected = infer.separate(release.load_release(self.release), wave, rate, 2,
                                  match_input_level=True)
        self.assertEqual(sorted(tracks), ["talk_speaker1.wav", "talk_speaker2.wav"])
        for track, reference in zip(tracks.values(), expected):
            torch.testing.assert_close(track, reference, rtol=0, atol=1e-4)

    def test_an_enrollment_writes_the_target_speaker(self):
        """1.5 s of enrollment: 36,000 samples at 24 kHz and a prefix of 48,000. Channel 1 speaks over the
        enrollment and 1.5 s in the mixture: the anchor is used, and the verifier is built but not asked."""
        p = torch.zeros(400, 8)
        p[:150, 1], p[200:350, 1], p[300:400, 4] = 0.9, 0.9, 0.8
        built = []

        class Verifier(StubVerifier):
            def __init__(self, device):
                super().__init__()
                built.append(device)

        with patch.object(Diarizer, "speaker_probabilities", lambda self, waveform, rate: p[None]), \
                patch.object(infer, "SpeakerVerifier", Verifier):
            printed = self.run_main("--enrollment", str(self.enrollment))
        tracks = self.written()
        self.assertEqual(sorted(tracks), ["talk_target.wav"])
        self.assertEqual(tuple(tracks["talk_target.wav"].shape), (48000,))
        self.assertIn("(anchor)", printed)
        self.assertEqual(len(built), 1)
        self.assertGreater(float(tracks["talk_target.wav"].abs().max()), 0.0)

    def test_options_that_exclude_each_other_are_refused(self):
        for options in (("--speakers", "0"), ("--speakers", "2", "--enrollment", str(self.enrollment)),
                        ("--match-input-level", "--enrollment", str(self.enrollment))):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_main(*options)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
