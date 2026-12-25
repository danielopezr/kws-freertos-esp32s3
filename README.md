# kws-freertos-esp32s3

Evaluating how FreeRTOS scheduling and memory management affect real-time keyword spotting (TinyML) on an ESP32-S3, using factorial experiments analysed with ANOVA.

Final project for an **Operating Systems** course. It measures how FreeRTOS scheduling decisions (core affinity, task priorities) and memory management decisions (internal SRAM vs. PSRAM, static vs. dynamic allocation, heap fragmentation) affect a TinyML **keyword spotting** application that listens to audio continuously at 16 kHz on an ESP32-S3.

## Status

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Repository and structure | ✅ |
| 1 | Models (DNN, CNN, DS-CNN), base firmware and baseline characterization | ✅ |
| 2 | Experiment A: scheduling | ✅ |
| 3 | Experiments B and C: memory and fragmentation | ✅ |
| 4 | Experiment D: alternative strategy and comparison | ✅ |

## Requirements

### Hardware

| Item | Model | Needed for |
| --- | --- | --- |
| Microcontroller | ESP32-S3 N16R8 (2 × Xtensa LX7 at 240 MHz, 512 KB SRAM, 8 MB octal PSRAM, 16 MB flash); tested on a VCC-GND YD-ESP32-S3, connected through its USB **UART** port | everything |
| Microphone | INMP441 (I2S): SCK → GPIO 12, WS → GPIO 11, SD → GPIO 10, L/R → GND, VDD → 3V3 | live demo only: the experiments play a fixed test sequence from flash |
| LED | LED with a 220 Ω resistor on GPIO 16 | optional, lights on each detection |
| Logic analyzer | 8-channel 24 MHz USB (fx2lafw) | optional, only to validate and calibrate the on-board measurements |

### Software

Developed and tested on Windows 11.

| Tool | Version | Needed for |
| --- | --- | --- |
| [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/v6.0.3/esp32s3/) | **v6.0.3** (`esp-tflite-micro` 1.4.3 supports up to v6.0) | building and flashing the firmware |
| Python | 3.10 or newer | board tools, experiment runner and analysis |
| Python 3.10–3.12 with TensorFlow ≥ 2.16, or Google Colab | | only to retrain the models or rebuild the test sequence |
| sigrok-cli (nightly build) and the WinUSB driver (Zadig) | | only with the logic analyzer ([details](firmware/README.md#1-drivers-and-tools-windows-once)) |

If no `COMx` port appears when the board is plugged in, install the WCH driver for its USB-UART chip (CH343 or CH340).

## Installation

1. Clone the repository and install the Python dependencies:

   ```bash
   git clone https://github.com/danielopezr/kws-freertos-esp32s3.git
   cd kws-freertos-esp32s3
   pip install -r experiments/requirements.txt -r analysis/requirements.txt
   ```

2. Install ESP-IDF v6.0.3 with the ESP-IDF Installation Manager, then open an ESP-IDF terminal (the activation script it creates) for the next steps:

   ```powershell
   winget install Espressif.EIM-CLI
   eim install -i v6.0.3 -t esp32s3 -n true
   ```

3. Build and flash the firmware. The trained INT8 models are already in [`firmware/main/models`](firmware/main/models), so no training is needed:

   ```bash
   cd firmware
   idf.py set-target esp32s3
   idf.py build
   idf.py -p COMx flash
   cd ..
   ```

4. Write the test sequence to its flash partition (once: reflashing the app does not erase it). The script downloads Speech Commands v2 (about 2.3 GB) and builds `test_sequence/out/sequence.raw`, whose SHA-256 must match [`test_sequence/manifest.json`](test_sequence/manifest.json); [`colab_sequence.ipynb`](test_sequence/colab_sequence.ipynb) builds the same file in Google Colab.

   ```bash
   python test_sequence/build_sequence.py --download     # regular Python (needs numpy)
   python -m esptool --chip esp32s3 -p COMx -b 921600 write-flash 0x310000 test_sequence/out/sequence.raw   # ESP-IDF terminal
   ```

Replace `COMx` with the board's port in every command.

## Running

All commands run from the repository root.

**Live demo with the microphone.** Say *yes, no, up, down, left, right, on, off, stop* or *go*: the LED lights up and the terminal prints the word and its score. Adjust `gain` (1–128) until the `LVL` lines show about −20 dBFS while speaking ([details](firmware/README.md#live-microphone-demoon)).

```bash
python firmware/tools/board.py COMx "CFG model=cnn affinity=split prio=equal load=off mem=sram alloc=static frag=0 seq=none demo=on seed=1 gain=4" --seconds 120
```

**One run with the test sequence** (about 5 minutes; prints every detection and a final `RESULT` line with the run's metrics):

```bash
python firmware/tools/board.py COMx "CFG model=cnn affinity=split prio=equal load=off mem=sram alloc=static frag=0 seq=full demo=off seed=1"
```

The `CFG` keys are the experiment factors: `model` (dnn, cnn, dscnn), `affinity` (same, split, none), `prio` (lower, equal, higher), `load` (off, on), `mem` (sram, psram), `alloc` (static, dynamic) and `frag` (0, 1, 2). See [`experiments/README.md`](experiments/README.md#uart-protocol).

**A full experiment and its statistical analysis.** The runner resets the board for every run, saves one row per run and can be interrupted and resumed. The committed results are in `experiments/results/`; to repeat an experiment from scratch, give it a new folder with `--out`.

```bash
python experiments/runner.py experiments/designs/A.yaml --dry-run                      # plan and estimated time
python experiments/runner.py experiments/designs/A.yaml --port COMx --out new_results/A
python analysis/analyze.py new_results/A --out new_reports/A                           # ANOVA, Tukey HSD and plots
```

`python analysis/analyze.py experiments/results/A` regenerates the committed report in `analysis/reports/A` from the committed data, without the board.

**Tests (no hardware needed):**

```bash
cd experiments && python -m unittest discover -s tests && cd ..
cd analysis && python -m unittest discover -s tests && cd ..
cd firmware && python -m unittest discover -s tools/tests && cd ..
```

Retraining the models is optional and described in [`training/README.md`](training/README.md).

## Layout

```
docs/           Final report and diagrams
training/       Model training, INT8 quantization and export (Python)
test_sequence/  Fixed 5-minute test sequence and its labels
firmware/       ESP-IDF project: FreeRTOS tasks T1–T4, TFLM and GPIO probes
experiments/    Factorial designs (A–D), UART experiment runner and results
analysis/       Descriptive statistics, ANOVA, Tukey HSD and plots
```

## Workflow

- `main` always builds; every change goes on its own branch (`feat/…`, `fix/…`) and is merged through a pull request.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/), e.g. `feat: add i2s capture task`.
- The dataset (Speech Commands v2) is **not** committed; it is downloaded by a script in `training/`.
- Experiment settings are sent over UART at runtime, so every run uses the same firmware binary.

## Authors

- Andrés Felipe Flórez Correa
- Daniel López Restrepo
