"""Plan step 8.5: compare the board's EVAL predictions with the INT8 model run in Python.

    python compare_eval.py --eval cnn=EVAL_cnn.log --eval dnn=EVAL_dnn.log --eval dscnn=EVAL_dscnn.log
                           [--c-mfcc mfcc_c.raw] [--json comparison.json]
    python compare_eval.py --dump-clips clips.raw     # the 150 clips, for the C MFCC host test

For each of the 150 clips of the test sequence (1 s slots from test_sequence/labels.csv, audio
from test_sequence/out/sequence.raw, the same bytes written to the board's flash) it computes the
MFCC with training/kws/features.py, normalises and quantises them as training/quantize.py does,
runs the flatbuffer compiled into the firmware (firmware/main/models/*_model_data.cc) with the
TFLite interpreter, and compares the class with the board's `EVAL,<clip>,<label>,<pred>` line
(C MFCC + TFLM on the ESP32-S3). Criterion (plan): >= 99 % of the clips with the same class,
against TFLite's reference kernels; the optimized (default) kernels are reported too.

--c-mfcc: output of firmware/components/kws_mfcc/host_test on --dump-clips, to check the C front
end on real audio as training/validate_mfcc_c.py does on synthetic signals.

Needs TensorFlow (Python 3.10-3.12) only for the model; the rest runs on numpy.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from kws import features as F  # noqa: E402

SEQUENCE = ROOT / "test_sequence" / "out" / "sequence.raw"
LABELS = ROOT / "test_sequence" / "labels.csv"
MODELS = ROOT / "firmware" / "main" / "models"
NORM = {"mean": -0.6560660446818979, "std": 6.152801217507387}  # kws_models.h, same for the three models


def load_clips(sequence=SEQUENCE, labels=LABELS):
    """The 150 one-second clips as int16 (150, 16000), their label ids and words."""
    audio = np.fromfile(sequence, dtype="<i2")
    rows = list(csv.DictReader(open(labels, newline="", encoding="utf-8")))
    clips = np.stack([audio[int(r["start"]):int(r["start"]) + F.CLIP_SAMPLES] for r in rows])
    return clips, np.array([int(r["label_id"]) for r in rows]), [r["word"] for r in rows]


def model_bytes(cc_path):
    """The flatbuffer embedded in a <name>_model_data.cc C array, checked against its _len."""
    text = Path(cc_path).read_text()
    body = text[text.index("{") + 1:text.index("};")]
    data = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))
    m = re.search(r"_len\s*=\s*(\d+)", text)
    if m and int(m.group(1)) != len(data):
        raise ValueError(f"{cc_path}: {len(data)} bytes but _len = {m.group(1)}")
    return data


def parse_eval(path):
    """{clip: (label, pred)} and the EVAL_SUMMARY fields from a board.py log."""
    preds, summary = {}, {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("EVAL,"):
            _, i, label, pred = line.split(",")
            preds[int(i)] = (int(label), int(pred))
        elif line.startswith("EVAL_SUMMARY,"):
            summary = dict(kv.split("=", 1) for kv in line.split(",")[1:])
    return preds, summary


def quantize(feat, scale, zero_point, norm=NORM):
    """training/quantize.py: normalise, divide by the input scale, round, add the zero point."""
    z = (feat - norm["mean"]) / norm["std"]
    return np.clip(np.round(z / scale + zero_point), -128, 127).astype(np.int8)


def run_tflite(flatbuffer, feats, kernels="ref"):
    """Class and int8 output of every clip with the TFLite interpreter.

    kernels="ref": TFLite's reference kernels, the ones TFLM ports (and ESP-NN must match);
    "optimized": the default interpreter (XNNPACK and optimized kernels), whose int8 rounding can
    differ by one step and flip a near tie."""
    import tensorflow as tf  # only here: the rest of the tool (and its tests) runs without TensorFlow

    resolver = tf.lite.experimental.OpResolverType
    it = tf.lite.Interpreter(model_content=flatbuffer, experimental_op_resolver_type=(
        resolver.BUILTIN_REF if kernels == "ref" else resolver.AUTO))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = inp["quantization"]
    q = quantize(feats, scale, zp)
    outputs = []
    for x in q:
        it.set_tensor(inp["index"], x.reshape(inp["shape"]))
        it.invoke()
        outputs.append(it.get_tensor(out["index"]).reshape(-1).copy())
    outputs = np.stack(outputs)
    return outputs.argmax(axis=1), outputs, q


def compare(labels, py_pred, board):
    """Agreement and accuracies over the clips the board reported."""
    idx = sorted(board)
    b_label = np.array([board[i][0] for i in idx])
    b_pred = np.array([board[i][1] for i in idx])
    if not np.array_equal(b_label, labels[idx]):
        raise ValueError("the board's labels do not match test_sequence/labels.csv")
    p = py_pred[idx]
    diff = [i for i, a, b in zip(idx, p, b_pred) if a != b]
    return {
        "clips": len(idx),
        "agree": len(idx) - len(diff),
        "agreement": (len(idx) - len(diff)) / len(idx),
        "acc_python": float((p == b_label).mean()),
        "acc_board": float((b_pred == b_label).mean()),
        "differ": [{"clip": i, "label": int(labels[i]), "python": int(py_pred[i]),
                    "board": int(board[i][1])} for i in diff],
    }


def mfcc_check(c_mfcc_path, py_feats, scale, zero_point):
    c = np.fromfile(c_mfcc_path, dtype="<f4").reshape(py_feats.shape)
    err = np.abs(c - py_feats)
    dq = np.abs(quantize(c, scale, zero_point).astype(int) - quantize(py_feats, scale, zero_point).astype(int))
    return {"max_abs_err": float(err.max()), "mean_abs_err": float(err.mean()),
            "int8_equal": float((dq == 0).mean()), "int8_max_diff": int(dq.max()), "values": int(err.size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", action="append", default=[], metavar="MODEL=LOG", help="board EVAL log per model")
    ap.add_argument("--c-mfcc", help="host_test output on --dump-clips (float32, 150 x 49 x 40)")
    ap.add_argument("--dump-clips", help="write the 150 clips (int16 raw) for host_test and exit")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()

    clips, labels, _ = load_clips()
    if args.dump_clips:
        clips.astype("<i2").tofile(args.dump_clips)
        print(f"{len(clips)} clips -> {args.dump_clips}")
        return 0
    feats = F.mfcc(clips)[..., None]  # (150, 49, 40, 1), the model input shape
    results, ok = {}, True

    for spec in args.eval:
        model, log = spec.split("=", 1)
        flat = model_bytes(MODELS / f"{model}_model_data.cc")
        board, summary = parse_eval(log)
        for kernels in ("ref", "optimized"):
            py_pred, _, _ = run_tflite(flat, feats, kernels)
            r = compare(labels, py_pred, board)
            r["acc_python_150"] = float((py_pred == labels).mean())
            if kernels == "ref":  # the criterion
                results[model] = dict(r, board_summary=summary)
                ok &= r["agreement"] >= 0.99
            else:
                results[model]["optimized_kernels"] = r
            print(f"{model:6s} {kernels:9s} clips {r['clips']:3d}  same class {r['agree']:3d} ({r['agreement']:.1%})  "
                  f"acc board {r['acc_board']:.1%}  acc python {r['acc_python']:.1%}")
            for d in r["differ"]:
                print(f"        clip {d['clip']:3d}: label {d['label']:2d}  python {d['python']:2d}  board {d['board']:2d}")

    if args.c_mfcc:
        import tensorflow as tf  # input scale and zero point straight from the flatbuffer
        it = tf.lite.Interpreter(model_content=model_bytes(MODELS / "cnn_model_data.cc"))
        scale, zp = it.get_input_details()[0]["quantization"]
        m = mfcc_check(args.c_mfcc, feats[..., 0], scale, zp)
        results["mfcc_c_vs_python"] = m
        ok &= m["int8_max_diff"] <= 1 and m["int8_equal"] >= 0.999
        print(f"MFCC C vs Python on {m['values']} values: max abs err {m['max_abs_err']:.2e}, "
              f"mean {m['mean_abs_err']:.2e}, int8 equal {m['int8_equal']:.4%}, max diff {m['int8_max_diff']}")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
