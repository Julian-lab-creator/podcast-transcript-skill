"""Offline regression tests. No model, microphone or network required."""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from scripts import transcribe as asr


def options(root):
    return argparse.Namespace(
        audio=root / "一 期.wav",
        out=root,
        engine="sensevoice",
        chunk_seconds=30,
        model_dir=None,
        max_chunks=None,
        threads=2,
        beam_size=5,
        offline=True,
    )


class AudioTests(unittest.TestCase):
    def test_blocks_preserve_every_sample_and_bound_memory(self):
        rng = np.random.default_rng(19)
        for count in [1, asr.RATE * 30, asr.RATE * 30 + 1, asr.RATE * 98 + 317]:
            with self.subTest(count=count):
                audio = rng.integers(-32768, 32768, size=count, dtype="<i2")
                parts = list(asr.blocks(io.BytesIO(audio.tobytes()), 30))
                self.assertEqual([final for _, final in parts], [False] * (len(parts) - 1) + [True])
                self.assertTrue(all(0 < len(piece) <= asr.RATE * 30 for piece, _ in parts))
                np.testing.assert_array_equal(
                    np.concatenate([part for part, _ in parts]), audio / 32768
                )

    def test_quiet_gap_wins(self):
        audio = np.ones(30 * asr.RATE, dtype=np.float32)
        audio[20 * asr.RATE : 21 * asr.RATE] = 0
        cut = asr.quiet_cut(audio, 14 * asr.RATE, 26 * asr.RATE)
        self.assertTrue(20 * asr.RATE < cut < 21 * asr.RATE)

    def test_long_speech_has_no_duplicate_or_lost_audio(self):
        v = MagicMock()
        v.is_speech_detected.return_value = True
        samples = np.full(55 * asr.RATE, 0.02, dtype=np.float32)
        spans = list(asr.speech_ranges(v, samples))
        self.assertEqual(v.accept_waveform.call_count, len(spans))
        self.assertTrue(np.all(samples == np.float32(0.02)))
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 55 * asr.RATE)
        self.assertTrue(all(end - start <= 26 * asr.RATE for start, end in spans))
        self.assertTrue(all(a[1] == b[0] for a, b in itertools.pairwise(spans)))

    def test_no_speech_and_quiet_tail(self):
        v = MagicMock()
        self.assertFalse(asr.has_speech(v, np.zeros(3000, dtype=np.float32)))
        v.accept_waveform.assert_not_called()
        v.is_speech_detected.return_value = False
        v.empty.return_value = False
        self.assertTrue(asr.has_speech(v, np.ones(1291, dtype=np.float32) * 0.001))
        v.flush.assert_called_once()
        self.assertEqual(len(v.accept_waveform.call_args.args[0]), 267)

    def test_word_times_do_not_fill_internal_silence(self):
        r = argparse.Namespace(
            tokens=list("今天。明天。"),
            timestamps=[0.5, 0.7, 0.9, 9.0, 9.2, 19.7],
            text="今天。明天。",
        )
        lines = list(asr.timed_text(r, asr.RATE, 21 * asr.RATE))
        self.assertEqual(
            lines,
            [
                (int(1.5 * asr.RATE), 2 * asr.RATE, "今天。"),
                (10 * asr.RATE, int(10.5 * asr.RATE), "明天。"),
            ],
        )
        r.text = "今天。 明天。"
        self.assertEqual(next(asr.timed_text(r, 0, 20 * asr.RATE))[2], r.text)
        r.text = "。"
        self.assertEqual(list(asr.timed_text(r, 0, 20 * asr.RATE)), [])

    def test_seek_is_verified_and_does_not_replay_the_beginning(self):
        audio = np.arange(3 * asr.RATE, dtype="<i2")
        key = asr.anchor(audio.astype("float32") / 32768)
        tail = audio[asr.RATE :].tobytes()
        process = MagicMock(stdout=io.BytesIO(tail + b"next block"))
        with patch.object(asr, "decoder", return_value=contextlib.nullcontext(process)) as decode:
            with asr.resume_decoder("episode", len(audio), key) as resumed:
                self.assertEqual(resumed.stdout.read(), b"next block")
            decode.assert_called_once_with("episode", asr.RATE)

    def test_bad_seek_falls_back_to_exact_pcm_offset(self):
        bad = MagicMock(stdout=io.BytesIO(bytes(4 * asr.RATE)))
        full = MagicMock(stdout=io.BytesIO(bytes(6 * asr.RATE) + b"next block"))
        with patch.object(
            asr, "decoder", side_effect=[contextlib.nullcontext(bad), contextlib.nullcontext(full)]
        ) as decode:
            with asr.resume_decoder("episode", 3 * asr.RATE, "wrong") as resumed:
                self.assertEqual(resumed.stdout.read(), b"next block")
            self.assertEqual(decode.call_count, 2)
        self.assertIsNone(asr.anchor(np.zeros(asr.RATE, dtype=np.float32)))

    def test_reject_truncated_resume(self):
        process = MagicMock(stdout=io.BytesIO(b"tiny"))
        with (
            patch.object(asr, "decoder", return_value=contextlib.nullcontext(process)),
            self.assertRaisesRegex(ValueError, "ended before"),
            asr.resume_decoder("episode", 4 * asr.RATE, None),
        ):
            self.fail("Cannot resume past EOF")

    def test_timestamp_rounding(self):
        self.assertEqual(asr.stamp(59.9999), "00:01:00.000")
        self.assertEqual(asr.stamp(3602.875), "01:00:02.875")

    def test_quota(self):
        with patch.object(asr.os, "sched_getaffinity", return_value=set(range(24)), create=True):
            for raw, expected in [("max 100000", 4), ("50000 100000", 1), ("200000 100000", 2)]:
                with patch.object(Path, "read_text", return_value=raw):
                    self.assertEqual(asr.cpu_threads(), expected)
            with patch.object(
                Path, "read_text", side_effect=[FileNotFoundError(), "100000", "100000"]
            ):
                self.assertEqual(asr.cpu_threads(), 1)


class LocalTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = options(self.root)

    def write_audio(self, seconds=66):
        with wave.open(str(self.args.audio), "wb") as f:
            f.setparams((1, 2, asr.RATE, 0, "NONE", "not compressed"))
            f.writeframes(bytes(asr.RATE * seconds * 2))

    def read(self, name):
        return (self.root / name).read_text(encoding="utf-8")

    def test_offline_cold_cache_rejects_download(self):
        with (
            patch.object(asr, "download") as download,
            self.assertRaisesRegex(ValueError, "Offline"),
        ):
            asr.sense_files(self.root, True)
        download.assert_not_called()

    def test_corrupt_cache_untouched(self):
        (self.root / "model.int8.onnx").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "Invalid model"):
            asr.sense_files(self.root, False)
        self.assertEqual((self.root / "model.int8.onnx").read_bytes(), b"unexpected")

    def test_archive_fallback_only_extracts_expected_regular_files(self):
        names = ("tokens.txt", "model.int8.onnx", "silero_vad.onnx")
        files = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
        archive = io.BytesIO()
        with tarfile.open(mode="w:bz2", fileobj=archive) as tar:
            for name in (*names[:2], "../../unwanted"):
                data = name.encode()
                entry = tarfile.TarInfo(asr.MODEL + "/" + name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
        data = archive.getvalue()

        def fetch(url, timeout):
            if url == asr.VAD_MIRROR:
                return io.BytesIO(b"silero_vad.onnx")
            if url.endswith(".tar.bz2"):
                return io.BytesIO(data)
            raise OSError("blocked")

        with (
            patch.object(asr, "FILES", files),
            patch.object(asr, "ARCHIVE_SHA", hashlib.sha256(data).hexdigest()),
            patch.object(asr.urllib.request, "urlopen", side_effect=fetch) as request,
        ):
            folder = self.root / "models"
            self.assertEqual(asr.sense_files(folder, False), folder)
            self.assertEqual({x.name for x in folder.iterdir()}, set(names))
            self.assertFalse((self.root / "unwanted").exists())
            request.reset_mock()
            self.assertEqual(asr.sense_files(folder, True), folder)
            request.assert_not_called()

    def test_download_checksum_failure_does_not_publish(self):
        with (
            patch.object(
                asr.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(b"wrong")
            ),
            self.assertRaisesRegex(OSError, "Checksum"),
        ):
            asr.sense_files(self.root, False)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_old_unverified_output(self):
        self.write_audio(1)
        (self.root / "transcript.jsonl").write_text("old")
        with self.assertRaisesRegex(ValueError, "without a checkpoint"):
            asr.run(self.args)
        self.assertEqual(self.read("transcript.jsonl"), "old")

    def test_decoder_failure_not_complete(self):
        self.write_audio(1)
        proc = MagicMock(stdout=io.BytesIO(b"\0" * 1600))
        proc.wait.return_value = 1
        with (
            patch.object(asr, "decoder", return_value=contextlib.nullcontext(proc)),
            self.assertRaisesRegex(RuntimeError, "FFmpeg failed"),
        ):
            asr.run(self.args)
        self.assertFalse((self.root / "report.json").exists())

    def test_whisper_keeps_original_parameters(self):
        module = MagicMock()
        module.WhisperModel.return_value.transcribe.return_value = ([], None)
        self.args.engine = "whisper"
        self.args.model_dir = self.root
        (self.root / "tokenizer.json").touch()
        with patch.dict(sys.modules, {"faster_whisper": module}):
            self.assertEqual(list(asr.engine(self.args)(np.zeros(asr.RATE))), [])
        self.assertEqual(
            module.WhisperModel.return_value.transcribe.call_args.kwargs,
            {
                "language": "zh",
                "beam_size": 5,
                "vad_filter": True,
                "condition_on_previous_text": False,
            },
        )

    def test_offline_whisper_does_not_fetch_missing_tokenizer(self):
        module = MagicMock()
        self.args.engine = "whisper"
        self.args.model_dir = self.root
        with (
            patch.dict(sys.modules, {"faster_whisper": module}),
            self.assertRaisesRegex(ValueError, "tokenizer"),
        ):
            asr.engine(self.args)
        module.WhisperModel.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_real_ffmpeg_interruption_resume_and_cache(self):
        self.write_audio()
        self.args.max_chunks = 1
        recognize = MagicMock(side_effect=lambda pcm: [(0, len(pcm), "片段")])
        with patch.object(asr, "engine", return_value=recognize):
            partial = asr.run(self.args)
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["chunks"], 1)
            before = self.read("transcript.jsonl")
            self.args.max_chunks = None
            complete = asr.run(self.args)
        self.assertEqual(complete["status"], "complete")
        self.assertEqual(complete["processed_seconds"], 66)
        self.assertEqual(complete["chunks"], recognize.call_count)
        self.assertEqual(complete["segments"], 3)
        self.assertTrue(self.read("transcript.jsonl").startswith(before))
        rows = [json.loads(row) for row in self.read("transcript.jsonl").splitlines()]
        self.assertEqual(rows[1]["start"], rows[0]["end"])
        self.assertEqual(rows[-1]["end"], 66)
        self.assertEqual(self.read("timeline.txt").count("片段"), 3)
        saved = self.read("transcript.jsonl")
        (self.root / "transcript.jsonl").unlink()
        with patch.object(asr, "decoder") as decoder, patch.object(asr, "engine") as engine:
            self.assertEqual(asr.run(self.args), complete)
            self.assertEqual(self.read("transcript.jsonl"), saved)
            decoder.assert_not_called()
            engine.assert_not_called()
        for changes in [{"engine": "whisper"}, {"chunk_seconds": 60}]:
            with (
                patch.multiple(self.args, **changes),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                asr.run(self.args)
        self.write_audio(65)
        with self.assertRaisesRegex(ValueError, "changed"):
            asr.run(self.args)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_no_speech_requires_review(self):
        self.write_audio(8)
        with patch.object(asr, "engine", return_value=lambda audio: []):
            summary = asr.run(self.args)
        self.assertEqual(summary["segments"], 0)
        self.assertEqual(summary["review_gaps_5s"], [[0, 8]])
        self.assertEqual(self.read("timeline.txt"), "")


if __name__ == "__main__":
    unittest.main()
