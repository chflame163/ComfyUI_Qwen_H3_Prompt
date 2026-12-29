"""Run from the node directory with python -m unittest discover -s tests."""

import unittest
from types import SimpleNamespace

from media import reference_audio_summary
from skills import detect_h3_mode


def clip(samples=24000, rate=48000, channels=2):
    # Expose shape only. No tensor reads, model or audio files are needed.
    return {
        "waveform": SimpleNamespace(shape=(1, channels, samples)),
        "sample_rate": rate,
    }


class ReferenceAudioTests(unittest.TestCase):
    def test_connected_audio_skips_the_image_intent_router(self):
        for pictures in (0, 1, 2, 3, 9):
            for tracks in (1, 2, 3):
                with self.subTest(pictures=pictures, tracks=tracks):
                    self.assertEqual(detect_h3_mode(pictures, 0, tracks), "ref2va")
        self.assertEqual(detect_h3_mode(2, 1, 1), "ref2va")

    def test_original_modes_remain_available_without_audio(self):
        for count, mode in enumerate(("t2va", None, None, "ref2va")):
            self.assertEqual(detect_h3_mode(count, 0), mode)
            self.assertEqual(detect_h3_mode(count, 0, 0), mode)
        self.assertEqual(detect_h3_mode(0, 1), "ref2va")
        self.assertEqual(reference_audio_summary([]), "")

    def test_audio_does_not_bypass_media_limits(self):
        for counts in [(0, 0, -1), (0, 0, 4), (10, 0, 1), (2, 4, 1)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                detect_h3_mode(*counts)

    def test_duration_uses_samples_per_channel_and_each_clips_rate(self):
        audios = [clip(), clip(samples=32000, rate=16000, channels=1)]
        self.assertEqual(
            reference_audio_summary(audios),
            "<Audio 1> (0.5 s), <Audio 2> (2 s)",
        )

    def test_malformed_clip_reports_its_own_number(self):
        invalid = [
            None,
            {},
            {"sample_rate": 44100},
            clip(rate=0),
            clip(rate=-1),
            clip(rate=True),
            clip(rate="48000"),
            clip(channels=0),
            clip(samples=0),
            dict(clip(), waveform=SimpleNamespace(shape=(1, 24000))),
            dict(clip(), waveform=SimpleNamespace(shape=(2, 1, 24000))),
        ]
        for audio in invalid:
            with self.subTest(audio=audio), self.assertRaisesRegex(ValueError, "Audio 2"):
                reference_audio_summary([clip(), audio])
