# Running the 1D-CNN on the Coral USB TPU

**Date:** 2026-11-27/28
**Hardware:** Raspberry Pi 4 (8 GB), Coral USB Accelerator on a USB 3 port
**Software:** Raspberry Pi OS 64-bit (Debian Trixie), Python 3.11 (Miniforge),
ai-edge-litert 1.2.0, libedgetpu1-std 16.0 (TF 2.19 build), Edge TPU Compiler 14.1

## Pipeline

1. Train the 1D-CNN in Keras on the Mac (`python -m model.train_1dcnn`).
2. Export to TFLite (`python -m model.export_tflite`): float32, int8, and an
   Edge TPU friendly int8 copy, calibrated on real recorded reps.
3. Compile the Edge TPU copy with the Edge TPU Compiler (Linux; we used Google Colab).
   All 6 operations map to the Edge TPU, 0 bytes are streamed off-chip.
4. Run on the Pi with the Coral (`python -m experiments.coral_benchmark`).

## Result (Raspberry Pi 4, 200 runs on 72 real reps)

| Model | ms / rep | Agrees with float model |
| --- | --- | --- |
| Pi CPU float32 | 0.25 | 100% |
| Pi CPU int8 | 0.25 | 100% |
| Coral Edge TPU | 0.52 | 100% |

The Coral gives exactly the same answers as the CPU. It is not faster for this
model: the model is tiny (48 KB), so sending data over USB costs more than the
computation itself. Either way a rep is classified in well under 1 ms, and we
classify once per rep (about every 2 seconds). The per-frame pose model is the
heavy part of ReMotion and is the better job for an accelerator.

## Result with the world-3D squat model (2026-11-28)

Model trained on the new MediaPipe world 3D recordings (2 people, 3 sessions),
Conv -> BatchNorm -> ReLU layout. Tested on the Raspberry Pi 4 with all 331
recorded reps (200 runs).

| Model | ms / rep | Agrees with float model |
| --- | --- | --- |
| Pi CPU float32 | 0.25 | 100% |
| Pi CPU int8 | 0.25 | 100% |
| Pi CPU int8, Edge TPU layout | 0.29 | 100% |
| Coral Edge TPU | 0.93 - 1.05 | 100% |

The Coral matches the CPU on every rep. It is slower here than in the first test
(0.5 ms) because the replacement cable connects it at USB 2 speed.

## Problems found and fixed

The first Coral version agreed with the CPU on only 18.5% of reps. We fixed
three separate problems, and proved the last one with small test models.

| # | Problem | How we found it | Fix |
| --- | --- | --- | --- |
| 1 | One glitch frame (shoulders almost on top of each other) made feature values of about +-300, so int8 rounded every normal value to zero (input step 2.586) | Printed the int8 input scale | Features clipped to +-6 shoulder widths, frames with tiny shoulder width treated as missing. Input step became 0.047 |
| 2 | New TensorFlow gives the Dense layer one int8 scale per output class (per-channel); the 2020 compiler does not support that | Listed the scales of every tensor in the model file | Edge TPU copy exported with one scale per tensor |
| 3 | BatchNorm placed after ReLU stays as separate MUL/ADD steps, which the Edge TPU computed wrongly | `experiments/coral_sanity.py`: tiny models adding one layer at a time. Only the models with BatchNorm after ReLU failed | Model changed to Conv -> BatchNorm -> ReLU, so BatchNorm folds into the convolution |

Sanity test result after the fix (Coral vs CPU on the same random inputs):

| Test model | Max difference | Same class |
| --- | --- | --- |
| Dense only, image conv, our (5,1) conv pattern, pooling, two convs | 0.000 | 100% |
| BatchNorm after ReLU | 4.482 | 48% |
| Full old layout (BatchNorm after ReLU) | 3.360 | 0% |
| Full new layout (BatchNorm before ReLU) | 0.000 | 100% |

## Setup notes

- Google's Coral apt server no longer works. The compiler comes from the
  `google-coral/edgetpu` GitHub repository; the Pi driver from the community
  `feranick/libedgetpu` releases (`trixie_arm64`).
- `tflite-runtime` is no longer on PyPI; `ai-edge-litert` replaces it.
- The first result table uses the old 2D recordings; the second table repeats it
  with the MediaPipe world 3D recordings.
- The live game does not use the Coral (see evaluation.md, section 2): for this
  model the Pi CPU is faster.
