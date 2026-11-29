# Board vs. Python INT8 (plan step 8.5)

Firmware `d741011`, 2026-11-28. Each of the 150 clips of the test sequence (the 1 s slots of
`test_sequence/labels.csv`) runs through the whole chain on the board (C MFCC + TFLM with ESP-NN)
and through `training/kws/features.py` + the TFLite interpreter on the PC, with the same flatbuffer
that is compiled into the firmware.

| Model | Same class, TFLite reference kernels | Same class, optimized kernels | Accuracy, board | Accuracy, PC (reference) |
| --- | --- | --- | --- | --- |
| DNN | 150 / 150 | 150 / 150 | 73.3 % | 73.3 % |
| CNN | 150 / 150 | 149 / 150 | 89.3 % | 89.3 % |
| DS-CNN (arena in PSRAM) | 150 / 150 | 148 / 150 | 91.3 % | 91.3 % |

The three differences with the optimized kernels (XNNPACK) are ties or near ties in the int8
output (48 vs. 48, 26 vs. 26, 38 vs. 35) that their rounding flips; TFLM ports TFLite's reference
kernels, and the board matches those in every clip.

The C MFCC front end (same code as the board, built for the PC) on the same 150 real clips: max abs
error 2.2e-5 against Python and 100 % of the 294 000 int8 model inputs identical.

## Reproduce

```bash
python firmware/tools/board.py COM7 "EVAL model=dnn" --quiet --log experiments/results/eval/EVAL_dnn.log
python firmware/tools/board.py COM7 "EVAL model=cnn" --quiet --log experiments/results/eval/EVAL_cnn.log
python firmware/tools/board.py COM7 "EVAL model=dscnn mem=psram" --quiet --log experiments/results/eval/EVAL_dscnn_psram.log

python firmware/tools/compare_eval.py --dump-clips clips.raw
gcc -O2 -std=c99 -Ifirmware/components/kws_mfcc/include -Ifirmware/components/kws_mfcc \
    firmware/components/kws_mfcc/kws_mfcc.c firmware/components/kws_mfcc/host_test/host_test.c -lm -o host_test
./host_test clips.raw mfcc_c.raw

# TensorFlow needs Python 3.10-3.12
python firmware/tools/compare_eval.py --eval dnn=experiments/results/eval/EVAL_dnn.log \
    --eval cnn=experiments/results/eval/EVAL_cnn.log --eval dscnn=experiments/results/eval/EVAL_dscnn_psram.log \
    --c-mfcc mfcc_c.raw --json experiments/results/eval/comparison.json
```
