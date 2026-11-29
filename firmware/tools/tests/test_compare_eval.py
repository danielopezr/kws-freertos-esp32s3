import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_eval import NORM, compare, model_bytes, parse_eval, quantize  # noqa: E402


class ModelBytesTest(unittest.TestCase):
    def test_reads_array_and_checks_length(self):
        cc = ('#include "x.h"\n\nalignas(16) const unsigned char g_x[] = {\n  0x20, 0x00, 0x54,\n  0xff\n};\n'
              "const unsigned int g_x_len = 4;\n")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x_model_data.cc"
            p.write_text(cc)
            self.assertEqual(model_bytes(p), bytes([0x20, 0x00, 0x54, 0xFF]))
            p.write_text(cc.replace("= 4;", "= 5;"))
            with self.assertRaises(ValueError):
                model_bytes(p)

    def test_firmware_models_match_their_length(self):
        models = Path(__file__).resolve().parents[2] / "main" / "models"
        for name in ("dnn", "cnn", "dscnn"):
            data = model_bytes(models / f"{name}_model_data.cc")
            self.assertEqual(data[4:8], b"TFL3")  # flatbuffer file identifier


class ParseEvalTest(unittest.TestCase):
    def test_lines_and_summary(self):
        log = ("READY\n> EVAL model=cnn\nEVAL,0,5,5\r\nEVAL,1,4,1\n"
               "EVAL_SUMMARY,model=cnn,mem=sram,correct=1,total=2,acc=0.5000,mfcc_clip_us=30422\n")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "EVAL_cnn.log"
            p.write_text(log)
            preds, summary = parse_eval(p)
        self.assertEqual(preds, {0: (5, 5), 1: (4, 1)})
        self.assertEqual(summary["model"], "cnn")
        self.assertEqual(summary["correct"], "1")


class QuantizeTest(unittest.TestCase):
    def test_matches_firmware_formula(self):
        # kws_infer.cc: lrintf((feat - mean) * (1 / (std * scale))) + zp, in float32
        scale, zp = 0.08214017003774643, 44
        feat = np.random.default_rng(0).normal(0, 8, 20000)
        k = np.float32(1.0) / np.float32(NORM["std"] * scale)
        fw = np.clip(np.rint((feat.astype(np.float32) - np.float32(NORM["mean"])) * k) + zp, -128, 127)
        py = quantize(feat, scale, zp)
        self.assertLessEqual(np.abs(fw - py).max(), 1)
        self.assertGreaterEqual((fw == py).mean(), 0.999)

    def test_saturates(self):
        q = quantize(np.array([-1e6, 1e6]), 0.08, 44)
        self.assertEqual(q.tolist(), [-128, 127])


class CompareTest(unittest.TestCase):
    def test_agreement_and_accuracies(self):
        labels = np.array([5, 4, 1, 2])
        py = np.array([5, 1, 1, 3])
        board = {0: (5, 5), 1: (4, 4), 2: (1, 1)}  # clip 3 not reported (e.g. a cut log)
        r = compare(labels, py, board)
        self.assertEqual(r["clips"], 3)
        self.assertEqual(r["agree"], 2)
        self.assertAlmostEqual(r["acc_board"], 1.0)
        self.assertAlmostEqual(r["acc_python"], 2 / 3)
        self.assertEqual(r["differ"], [{"clip": 1, "label": 4, "python": 1, "board": 4}])

    def test_label_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            compare(np.array([5, 4]), np.array([5, 4]), {0: (5, 5), 1: (3, 4)})


if __name__ == "__main__":
    unittest.main()
