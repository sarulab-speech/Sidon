"""Speaker kernels and the speaker activities that drive them: NeMo's injection formula and the order of its two
steps, the energy VAD of the clean tracks, and the diarizer's probabilities turned into target and background
activities (detected speakers, a known speaker count, the Hungarian channel assignment)."""

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtsidon_fixtures import background_of, pairs, probabilities  # noqa: E402

from sidon.model.mtsidon.speaker_kernel import (HOP, MAX_SPEAKERS, MIN_SPEECH_S, SR, SpeakerKernels,  # noqa: E402
                                                at_frames, detected_activity, fit_frames, kernel, match_channels,
                                                oracle_activity, top_activity, union)

LOUD = 0.1  # the amplitude of speech in the VAD tests: -23 dBFS


def track(frames: int, runs) -> torch.Tensor:
    """A 24 kHz track of `frames` 20-ms frames: silence, and over each run (first frame, end frame, amplitude) a
    200 Hz tone. A frame holds four periods of it, so every frame of a run has exactly the same level."""
    tone = torch.sin(2 * math.pi * 200 * torch.arange(frames * HOP) / SR)
    wave = torch.zeros(frames * HOP)
    for start, end, amplitude in runs:
        wave[start * HOP:end * HOP] = amplitude * tone[start * HOP:end * HOP]
    return wave


def active_frames(wave: torch.Tensor, frames: int) -> list[int]:
    return oracle_activity(wave[None, None], frames)[0, 0].nonzero().flatten().tolist()


class KernelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)

    def test_the_injection_is_nemos_formula_with_the_background_on_the_updated_x(self):
        """x = x + K_spk(x * a); x = x + K_bg(x * b): the background kernel reads the output of the first step."""
        kernels = SpeakerKernels(6, dropout=0.5).eval()
        x, a, b = torch.randn(3, 7, 6), torch.rand(3, 7), torch.rand(3, 7)
        first = x + kernels.target[3](torch.relu(kernels.target[0](x * a[..., None])))
        expected = first + kernels.background[3](torch.relu(kernels.background[0](first * b[..., None])))
        out = kernels(x, a, b)
        self.assertEqual(out.shape, x.shape)
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-6)
        # Both kernels on the original x would be another model.
        parallel = first + kernels.background(x * b[..., None])
        self.assertFalse(torch.allclose(out, parallel, atol=1e-4))
        # The two activities are not interchangeable.
        self.assertFalse(torch.allclose(out, kernels(x, b, a), atol=1e-4))

    def test_each_kernel_is_linear_relu_dropout_linear_of_the_hidden_width(self):
        kernels = SpeakerKernels(6)
        for module in (kernels.target, kernels.background):
            self.assertEqual([type(m).__name__ for m in module], ["Linear", "ReLU", "Dropout", "Linear"])
            self.assertEqual(module[2].p, 0.5)  # NeMo's default
            for layer in (module[0], module[3]):
                self.assertEqual((layer.in_features, layer.out_features), (6, 6))
        self.assertEqual(SpeakerKernels(6, dropout=0.1).background[2].p, 0.1)
        self.assertEqual(kernel(5, 0.25)[2].p, 0.25)
        # Two kernels with their own weights, and nothing else.
        self.assertEqual(sorted(kernels.state_dict()),
                         sorted(f"{name}.{layer}.{kind}" for name in ("target", "background") for layer in (0, 3)
                                for kind in ("weight", "bias")))
        self.assertFalse(torch.equal(kernels.target[0].weight, kernels.background[0].weight))

    def test_dropout_acts_in_training_only(self):
        kernels = SpeakerKernels(16)
        x, a, b = torch.randn(2, 9, 16), torch.rand(2, 9), torch.rand(2, 9)
        self.assertFalse(torch.equal(kernels.train()(x, a, b), kernels(x, a, b)))
        self.assertTrue(torch.equal(kernels.eval()(x, a, b), kernels(x, a, b)))

    def test_activities_must_be_on_the_hidden_states_frames(self):
        kernels = SpeakerKernels(6).eval()
        x, a = torch.randn(3, 7, 6), torch.rand(3, 7)
        for target, background in ((a[:, :5], a), (a, a[:, :5]), (a[:2], a), (a[..., None], a)):
            with self.assertRaisesRegex(ValueError, "Activities"):
                kernels(x, target, background)
        # Binary activities of another type are taken as they are.
        torch.testing.assert_close(kernels(x, a > 0.5, a > 0.2), kernels(x, (a > 0.5).float(), (a > 0.2).float()))


class OracleActivityTests(unittest.TestCase):
    """The energy VAD of the clean tracks (the reference activities of training)."""

    def setUp(self):
        torch.set_num_threads(2)

    def test_the_activity_follows_the_speech(self):
        """Speech from 1.0 to 2.0 s with a 0.2-s pause (closed) and a 0.06-s click at 3.0 s (dropped): active from
        0.1 s before to 0.1 s after the speech, and nowhere else."""
        wave = track(200, [(50, 70, LOUD), (80, 100, LOUD), (150, 153, LOUD)])
        out = oracle_activity(wave[None, None], 200)
        self.assertEqual((tuple(out.shape), out.dtype), ((1, 1, 200), torch.float32))
        self.assertEqual(out.unique().tolist(), [0.0, 1.0])
        self.assertEqual(out[0, 0].nonzero().flatten().tolist(), list(range(45, 105)))
        # The threshold is relative: the scale does not matter. Silence is never active.
        torch.testing.assert_close(oracle_activity(3 * wave[None, None], 200), out)
        self.assertEqual(float(oracle_activity(torch.zeros(1, 1, 200 * HOP), 200).sum()), 0.0)

    def test_tracks_are_independent(self):
        first = track(200, [(50, 100, LOUD)])
        second = track(200, [(120, 180, 0.01)])  # 20 dB quieter: its own threshold
        both = oracle_activity(torch.stack((first, second, torch.zeros_like(first)))[None].repeat(2, 1, 1), 200)
        self.assertEqual(tuple(both.shape), (2, 3, 200))
        for b in range(2):
            self.assertEqual(both[b, 0].nonzero().flatten().tolist(), list(range(45, 105)))
            self.assertEqual(both[b, 1].nonzero().flatten().tolist(), list(range(115, 185)))
            self.assertEqual(float(both[b, 2].sum()), 0.0)

    def test_the_threshold_is_30_db_under_the_loud_frames(self):
        """Frames 25 dB under the speech are active and frames 35 dB under it are not."""
        wave = track(200, [(50, 100, LOUD), (120, 150, LOUD * 10 ** (-25 / 20)), (170, 190, LOUD * 10 ** (-35 / 20))])
        self.assertEqual(active_frames(wave, 200), list(range(45, 105)) + list(range(115, 155)))

    def test_nothing_under_minus_55_dbfs_is_active(self):
        """A constant level has no frame 30 dB under its loudest ones, so only the absolute floor decides."""
        self.assertEqual(active_frames(track(200, [(0, 200, 0.001)]), 200), [])  # -63 dBFS
        self.assertEqual(active_frames(track(200, [(0, 200, 0.01)]), 200), list(range(200)))  # -43 dBFS

    def test_gaps_under_300_ms_are_closed(self):
        """A 0.28-s gap (14 frames) is closed, a 0.30-s gap (15 frames) stays: 5 frames of it after the padding."""
        closed = track(200, [(20, 50, LOUD), (64, 100, LOUD)])
        kept = track(200, [(20, 50, LOUD), (65, 100, LOUD)])
        self.assertEqual(active_frames(closed, 200), list(range(15, 105)))
        self.assertEqual(active_frames(kept, 200), list(range(15, 55)) + list(range(60, 105)))

    def test_runs_under_150_ms_are_dropped(self):
        """0.14 s (7 frames) is not speech, 0.16 s (8 frames) is. The gaps are closed first, so two short runs
        0.08 s apart count as one."""
        self.assertEqual(active_frames(track(100, [(40, 47, LOUD)]), 100), [])
        self.assertEqual(active_frames(track(100, [(40, 48, LOUD)]), 100), list(range(35, 53)))
        self.assertEqual(active_frames(track(100, [(40, 45, LOUD), (49, 54, LOUD)]), 100), list(range(35, 59)))
        # A track shorter than the shortest run has no speech.
        self.assertEqual(active_frames(track(5, [(0, 5, LOUD)]), 5), [])

    def test_the_padding_stops_at_the_ends(self):
        self.assertEqual(active_frames(track(60, [(0, 20, LOUD)]), 60), list(range(0, 25)))
        self.assertEqual(active_frames(track(60, [(45, 60, LOUD)]), 60), list(range(40, 60)))
        # Speech up to the last sample is not eroded by the gap closing.
        self.assertEqual(active_frames(track(60, [(0, 60, LOUD)]), 60), list(range(60)))

    def test_frames_are_cut_or_padded_with_the_last_value(self):
        ending = track(50, [(30, 50, LOUD)])  # speaks to the end
        stopping = track(50, [(10, 30, LOUD)])
        self.assertEqual(active_frames(ending, 55), list(range(25, 55)))
        self.assertEqual(active_frames(stopping, 55), list(range(5, 35)))
        self.assertEqual(active_frames(ending, 40), list(range(25, 40)))
        # Samples after the last whole frame are dropped.
        longer = torch.cat((ending, LOUD * torch.ones(HOP // 2)))
        self.assertEqual(tuple(oracle_activity(longer[None, None], 50).shape), (1, 1, 50))
        self.assertEqual(active_frames(longer, 50), list(range(25, 50)))
        # Less than one frame of audio is one (silent) frame.
        short = oracle_activity(LOUD * torch.ones(2, 3, 100), 4)
        self.assertEqual((tuple(short.shape), float(short.sum())), ((2, 3, 4), 0.0))


class DetectedActivityTests(unittest.TestCase):
    """An unknown speaker count: the channels with at least a second of speech."""

    def setUp(self):
        # At 10 ms over 4 s: channel 3 speaks 2 s from 0.5 s, channel 0 1.5 s from 1.0 s, channel 5 0.6 s (too
        # little) and channel 1 1.2 s from 2.5 s.
        self.p = probabilities(400, {3: [(50, 250, 0.9)], 0: [(100, 250, 0.8)], 5: [(300, 360, 0.9)],
                                     1: [(250, 370, 0.7)]})

    def test_the_constants(self):
        self.assertEqual((SR, HOP, MIN_SPEECH_S, MAX_SPEAKERS), (24000, 480, 1.0, 4))

    def test_speakers_come_in_order_of_arrival_with_every_other_channel_as_background(self):
        target, background, score = detected_activity(self.p, 200)
        at20 = pairs(self.p)  # [8, 200]
        self.assertEqual([tuple(x.shape) for x in (target, background, score)], [(3, 200), (3, 200), (3,)])
        torch.testing.assert_close(target, at20[[3, 0, 1]])
        for row, channel in enumerate((3, 0, 1)):
            torch.testing.assert_close(background[row], background_of(at20, channel))
        # The background holds the channel that is not a speaker, too: 0.6 s of channel 5 from 3.0 s.
        torch.testing.assert_close(background[:, 150:180], torch.full((3, 30), 0.9))
        # score = seconds / 2, at most 1.
        torch.testing.assert_close(score, torch.tensor([1.0, 0.75, 0.6]))

    def test_the_channels_are_returned_on_request_and_change_nothing(self):
        plain = detected_activity(self.p, 200)
        with_channels = detected_activity(self.p, 200, return_channels=True)
        self.assertEqual(len(with_channels), 4)
        for a, b in zip(plain, with_channels):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual((with_channels[3].tolist(), with_channels[3].dtype), ([3, 0, 1], torch.int64))

    def test_a_speaker_has_one_second_of_20_ms_frames_above_one_half(self):
        p = probabilities(400, {0: [(0, 100, 0.9)],  # 1.00 s: a speaker
                                1: [(2, 100, 0.9)],  # 0.98 s: not one
                                2: [(0, 400, 0.5)],  # never above one half
                                # 1.00 s at 10 ms, but starting on an odd frame: its first and last 20-ms frames
                                # average 0.45, which leaves 0.98 s
                                3: [(201, 301, 0.9)],
                                4: [(100, 220, 0.51)]})  # 1.20 s just above one half
        channels = detected_activity(p, 200, return_channels=True)[3]
        self.assertEqual(channels.tolist(), [0, 4])
        # The minimum is a parameter.
        self.assertEqual(detected_activity(p, 200, min_speech_s=0.97, return_channels=True)[3].tolist(), [0, 1, 4, 3])
        self.assertEqual(detected_activity(p, 200, min_speech_s=1.1, return_channels=True)[3].tolist(), [4])

    def test_every_detected_speaker_scores_at_least_one_half(self):
        """The score is at least 0.5 exactly for a detected speaker (callers keep the tracks whose score is at
        least 0.5): 0.5 for a speaker with exactly the minimum of speech."""
        p = probabilities(400, {0: [(0, 100, 0.9)], 1: [(150, 300, 0.9)], 2: [(310, 400, 0.9)]})  # 1.0, 1.5, 0.9 s
        _, _, score, channels = detected_activity(p, 200, return_channels=True)
        self.assertEqual(channels.tolist(), [0, 1])
        self.assertEqual(score.tolist(), [0.5, 0.75])

    def test_the_limit_keeps_the_most_active_speakers_still_in_order_of_arrival(self):
        """Channel 1 arrives first and speaks 1.4 s at 0.95, channel 0 speaks 2.0 s at 0.6, channel 2 arrives last
        and speaks 2.5 s at 0.9. The most active are those with the largest summed probability: 2, then 1, then 0."""
        p = probabilities(400, {1: [(0, 140, 0.95)], 0: [(100, 300, 0.6)], 2: [(150, 400, 0.9)]})
        at20 = pairs(p)

        def found(limit):
            return detected_activity(p, 200, limit=limit, return_channels=True)

        self.assertEqual(found(3)[3].tolist(), [1, 0, 2])
        self.assertEqual(found(2)[3].tolist(), [1, 2])
        self.assertEqual(found(1)[3].tolist(), [2])
        target, background, score, _ = found(2)
        torch.testing.assert_close(target, at20[[1, 2]])
        # The speaker dropped by the limit stays in the others' background.
        torch.testing.assert_close(background[0], background_of(at20, 1))
        torch.testing.assert_close(background[0, 70:75], torch.full((5,), 0.6))
        torch.testing.assert_close(score, torch.tensor([0.7, 1.0]))

    def test_the_default_limit_is_four_speakers(self):
        p = probabilities(400, {k: [(20 * k, 20 * k + 150 + 10 * k, 0.9)] for k in range(6)})  # 1.5 to 2.0 s each
        self.assertEqual(detected_activity(p, 200, return_channels=True)[3].tolist(), [2, 3, 4, 5])
        self.assertEqual(detected_activity(p, 200, limit=8, return_channels=True)[3].tolist(), list(range(6)))

    def test_nobody_detected_gives_empty_activities(self):
        quiet = probabilities(400, {2: [(0, 80, 0.9)], 6: [(0, 400, 0.4)]})
        for p in (torch.zeros(400, 8), quiet):
            target, background, score, channels = detected_activity(p, 200, return_channels=True)
            self.assertEqual([tuple(x.shape) for x in (target, background, score, channels)],
                             [(0, 200), (0, 200), (0,), (0,)])

    def test_without_a_minimum_and_with_a_limit_of_one_the_most_active_channel_is_taken(self):
        """What inference falls back on when nobody is detected: no threshold on the amount of speech."""
        for p, expected in ((probabilities(400, {2: [(0, 80, 0.9)], 6: [(100, 160, 0.9)]}), 2),
                            (probabilities(400, {4: [(0, 400, 0.3)], 1: [(50, 150, 0.45)]}), 4)):
            target, background, _, channels = detected_activity(p, 200, min_speech_s=0.0, limit=1,
                                                                return_channels=True)
            self.assertEqual(channels.tolist(), [expected])
            torch.testing.assert_close(target, pairs(p)[[expected]])
            torch.testing.assert_close(background, background_of(pairs(p), expected)[None])

    def test_frames_are_cut_or_padded_with_the_last_value(self):
        p = probabilities(400, {3: [(50, 250, 0.9)], 1: [(250, 400, 0.7)]})  # channel 1 speaks to the end
        at20 = pairs(p)
        target, background, _ = detected_activity(p, 180)
        torch.testing.assert_close(target, at20[[3, 1], :180])
        torch.testing.assert_close(background, torch.stack((background_of(at20, 3), background_of(at20, 1)))[:, :180])
        target, background, _ = detected_activity(p, 230)
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((2, 230), (2, 230)))
        torch.testing.assert_close(target[:, :200], at20[[3, 1]])
        torch.testing.assert_close(target[:, 200:], torch.tensor([0.0, 0.7])[:, None].expand(2, 30))
        torch.testing.assert_close(background[:, 200:], torch.tensor([0.7, 0.0])[:, None].expand(2, 30))

    def test_a_single_channel_has_no_background(self):
        target, background, score = detected_activity(torch.full((300, 1), 0.8), 150)
        torch.testing.assert_close(target, torch.full((1, 150), 0.8))
        self.assertEqual((tuple(background.shape), float(background.abs().sum())), ((1, 150), 0.0))
        torch.testing.assert_close(score, torch.ones(1))


class TopActivityTests(unittest.TestCase):
    """A known speaker count: the most active channels, whatever their amount of speech."""

    def setUp(self):
        # Three channels at 10 ms: channel 2 talks most but arrives last, channel 1 talks least (0.04 s).
        self.p = probabilities(40, {0: [(4, 16, 0.9)], 1: [(10, 14, 0.8)], 2: [(20, 40, 0.7)]}, channels=3)[None]

    def test_the_most_active_channels_in_order_of_arrival(self):
        target, background = top_activity(self.p, 2, 20)
        at20 = pairs(self.p[0])  # [3, 20]
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((1, 2, 20), (1, 2, 20)))
        torch.testing.assert_close(target[0], at20[[0, 2]])
        # A speaker's background is every other channel, the unchosen channel 1 included.
        torch.testing.assert_close(background[0, 0], background_of(at20, 0))
        torch.testing.assert_close(background[0, 1], background_of(at20, 2))
        torch.testing.assert_close(background[0, 1, 5:7], torch.full((2,), 0.9))  # channel 0 over channel 1
        one, others = top_activity(self.p, 1, 20)
        torch.testing.assert_close(one[0], at20[[2]])
        torch.testing.assert_close(others[0, 0], background_of(at20, 2))

    def test_there_is_no_minimum_of_speech(self):
        target, background = top_activity(self.p, 3, 20)
        at20 = pairs(self.p[0])
        torch.testing.assert_close(target[0], at20)  # arrival: channels 0, 1, 2
        for k in range(3):
            torch.testing.assert_close(background[0, k], background_of(at20, k))

    def test_a_channel_never_above_one_half_comes_last(self):
        """Arrival is the first frame above 0.5: a channel that murmurs from the start has not arrived."""
        p = probabilities(40, {1: [(0, 40, 0.3)], 2: [(20, 30, 0.9)]}, channels=3)[None]
        target, _ = top_activity(p, 2, 20)
        torch.testing.assert_close(target[0], pairs(p[0])[[2, 1]])
        silent, _ = top_activity(torch.zeros(1, 40, 3), 2, 20)
        self.assertEqual((tuple(silent.shape), float(silent.abs().sum())), ((1, 2, 20), 0.0))

    def test_mixtures_of_a_batch_are_independent(self):
        other = probabilities(40, {2: [(0, 30, 0.9)], 1: [(8, 40, 0.8)], 0: [(30, 34, 0.6)]}, channels=3)[None]
        target, background = top_activity(torch.cat((self.p, other)), 2, 20)
        for row, p in enumerate((self.p, other)):
            alone_target, alone_background = top_activity(p, 2, 20)
            torch.testing.assert_close(target[row], alone_target[0])
            torch.testing.assert_close(background[row], alone_background[0])
        torch.testing.assert_close(target[1], pairs(other[0])[[2, 1]])

    def test_at_most_the_diarizers_channels_and_frames_cut_or_padded(self):
        target, background = top_activity(self.p, 5, 20)
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((1, 3, 20), (1, 3, 20)))
        target, background = top_activity(self.p, 2, 23)
        self.assertEqual((tuple(target.shape), tuple(background.shape)), ((1, 2, 23), (1, 2, 23)))
        at20 = pairs(self.p[0])
        torch.testing.assert_close(target[0, :, :20], at20[[0, 2]])
        torch.testing.assert_close(target[0, :, 20:], torch.tensor([0.0, 0.7])[:, None].expand(2, 3))
        self.assertEqual(tuple(top_activity(self.p, 2, 12)[0].shape), (1, 2, 12))
        torch.testing.assert_close(top_activity(self.p, 2, 12)[1][0, 1], background_of(at20, 2)[:12])


class HelperTests(unittest.TestCase):
    def test_probabilities_are_averaged_in_pairs_to_20_ms(self):
        p = torch.arange(2 * 7 * 3).reshape(2, 7, 3).float() / 100
        out = at_frames(p)
        self.assertEqual(tuple(out.shape), (2, 3, 3))  # the odd last frame is dropped
        for frame in range(3):
            torch.testing.assert_close(out[:, :, frame], (p[:, 2 * frame] + p[:, 2 * frame + 1]) / 2)
        torch.testing.assert_close(at_frames(p[0:1])[0], pairs(p[0]))  # the tests' own helper agrees
        single = at_frames(p[:, :1])  # one 10-ms frame is kept as it is
        self.assertEqual(tuple(single.shape), (2, 3, 1))
        torch.testing.assert_close(single[:, :, 0], p[:, 0])

    def test_channels_are_assigned_by_overlap(self):
        reference = torch.zeros(3, 30)
        reference[0, :10], reference[1, 10:20], reference[2, 20:] = 1, 1, 1
        channels = torch.zeros(4, 30)
        channels[2, :10], channels[0, 10:20], channels[1, 20:] = 0.9, 0.8, 0.7
        self.assertEqual(match_channels(reference, channels), [2, 0, 1])
        # Fewer channels than speakers: one speaker is left without a channel.
        self.assertEqual(match_channels(reference, channels[:2]), [-1, 0, 1])

    def test_the_assignment_is_the_best_one_to_one_not_each_speakers_best_channel(self):
        """Speaker 0 overlaps channel 0 on 10 frames and channel 1 on 9, speaker 1 only channel 0, on 9 frames.
        Each speaker's best channel is channel 0, and giving it to speaker 0 leaves speaker 1 with nothing (a total
        of 10): the assignment with the largest total, 18, is the other one."""
        channels = torch.zeros(2, 30)
        channels[0, :10], channels[0, 20:29], channels[1, 10:19] = 1, 1, 1
        reference = torch.zeros(2, 30)
        reference[0, :19], reference[1, 20:29] = 1, 1
        self.assertEqual(match_channels(reference, channels), [1, 0])
        # The overlap is soft: sum_t min(reference, probability). 12 frames at 0.5 are less than 10 at 0.9.
        channels = torch.zeros(2, 30)
        channels[0, :12], channels[1, 12:22] = 0.5, 0.9
        self.assertEqual(match_channels(torch.ones(1, 30), channels), [1])

    def test_fit_frames_cuts_or_repeats_the_last_value(self):
        x = torch.arange(12.0).reshape(2, 1, 6)
        self.assertTrue(torch.equal(fit_frames(x, 6), x))
        self.assertTrue(torch.equal(fit_frames(x, 4), x[..., :4]))
        longer = fit_frames(x, 9)
        self.assertEqual(tuple(longer.shape), (2, 1, 9))
        self.assertTrue(torch.equal(longer[..., :6], x))
        self.assertTrue(torch.equal(longer[..., 6:], x[..., -1:].expand(2, 1, 3)))
        self.assertTrue(torch.equal(fit_frames(torch.tensor([0.25]), 3), torch.full((3,), 0.25)))

    def test_the_union_is_the_maximum_and_zero_for_no_speaker(self):
        x = torch.rand(2, 3, 5, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(union(x, 1), x.amax(1)))
        self.assertTrue(torch.equal(union(x, 0), x.amax(0)))
        self.assertTrue(torch.equal(union(x[:, :0], 1), torch.zeros(2, 5)))
        self.assertTrue(torch.equal(union(torch.zeros(0, 5), 0), torch.zeros(5)))


if __name__ == "__main__":
    unittest.main()
