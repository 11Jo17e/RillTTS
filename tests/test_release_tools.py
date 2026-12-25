import math
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from cpuRTF_benchmark import read_requests, summarize
from rill_tts_onnx.runtime import _chunk_ids
from rill_tts_onnx.tokenizer import normalize_chinese_punctuation, tokenize


compare = runpy.run_path(str(Path(__file__).resolve().parents[1] / "onnx/validate.py"))["compare"]


class ReleaseToolTests(unittest.TestCase):
    def test_demo_chinese_punctuation_preserves_decimals_and_english(self):
        self.assertEqual(normalize_chinese_punctuation("温度 3.14,真的么！？"), "温度 3.14，真的么。")
        self.assertEqual(normalize_chinese_punctuation("Hello, really?!"), "Hello, really?!")
        self.assertIn("，", tokenize("你好，继续。", chinese_punctuation=True))
        self.assertIn(",", tokenize("你好，继续。"))

    def test_benchmark_manifest_resolves_paths_and_requires_unique_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "requests.jsonl"
            request = '{"utt":"first","wav":"ref.wav","ref":"Hello","text":"Hi","seconds":1}'
            manifest.write_text(request + "\n", encoding="utf-8")
            self.assertEqual(read_requests(manifest)[0]["wav"], manifest.parent / "ref.wav")
            manifest.write_text(request + "\n" + request + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique utt"):
                read_requests(manifest)

    def test_benchmark_pools_rtf_by_audio_duration(self):
        result = summarize([
            {"audio_seconds": 1, "wall_seconds": 1, "ttfa_seconds": 0.1},
            {"audio_seconds": 3, "wall_seconds": 1, "ttfa_seconds": 0.3},
        ])
        self.assertEqual(result["rtf"], 0.5)
        self.assertAlmostEqual(result["ttfa_p50_ms"], 200)

    def test_stream_chunk_boundaries_follow_reference_and_first_block(self):
        ids = _chunk_ids(prefix=35, end=76, branches=3, first=8, later=32)
        expected = [1] * 32 + [2] * 3 + [3] * 8 + [4] * 32 + [5]
        np.testing.assert_array_equal(ids, np.tile(expected, (3, 1)))

    def test_pcm_check_rejects_chunk_boundary_mismatches_and_nan(self):
        expected = [np.array([0, 0]), np.array([0])]
        with self.assertRaisesRegex(ValueError, "block shapes differ"):
            compare(expected, [np.array([0, 0, 0])], 3, 0.001)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            compare(expected, [np.array([0, 0]), np.array([math.nan])], 3, 0.001)
        self.assertTrue(compare(expected, expected, 3, 0.001)["passed"])
        self.assertFalse(compare(expected, [np.array([0, 0]), np.array([1])], 3, 0.001)["passed"])
