"""
ReMotion - Coral sanity check with tiny models of known behaviour.

Each tiny model exists twice: a CPU int8 version and the same model compiled for
the Edge TPU. Both get the same random inputs. If the Coral works, both give
(almost) the same raw outputs. This separates "the Coral setup is broken" from
"something in our model does not work on the Edge TPU".

Models (in experiments/coral_sanity_models/), first round:
    fc                 one Dense layer
    conv_image         normal image convolution (16x16x3)
    conv_1wide_102ch   our pattern: 30 frames x 102 features, (5,1) kernels
    conv_1wide_32ch    same pattern with fewer channels
Second round, adding one part of the ReMotion model at a time:
    a_conv64 .. e_two_convs   convolution, BatchNorm after ReLU, pooling, two convs
    f_full_ours               the full ReMotion layout (BatchNorm after ReLU)
    g_full_bn_before_relu     the same with BatchNorm before ReLU (folds into the conv)

Run on the Pi from the ReMotion folder (Coral plugged in):
    python -m experiments.coral_sanity
"""
import gc
from pathlib import Path

import numpy as np

from model.tflite_model import TFLiteModel

FOLDER = Path(__file__).parent / "coral_sanity_models"
# every model that has both a CPU file and a compiled _edgetpu file in the folder
NAMES = sorted(p.stem[:-len("_edgetpu")] for p in FOLDER.glob("*_edgetpu.tflite"))


def raw_outputs(model, inputs):
    return np.stack([model._run(x) for x in inputs])


def main(runs=50, seed=0):
    rng = np.random.default_rng(seed)
    print(f"{'model':22s} {'max diff':>9s} {'out step':>9s} {'same class':>11s} {'Coral output varies?':>21s}")
    for name in NAMES:
        cpu = TFLiteModel(FOLDER / f"{name}.tflite")
        inputs = [np.clip(rng.normal(size=cpu.input_shape), -3, 3).astype(np.float32)
                  for _ in range(runs)]
        expected = raw_outputs(cpu, inputs)
        del cpu
        tpu = TFLiteModel(FOLDER / f"{name}_edgetpu.tflite", edgetpu=True)
        got = raw_outputs(tpu, inputs)
        step = tpu.out["quantization"][0]
        del tpu
        gc.collect()                      # release the Coral before the next model
        diff = np.abs(expected - got).max()
        same = (expected.argmax(1) == got.argmax(1)).mean()
        varies = "yes" if got.std(axis=0).max() > step else "NO (constant)"
        print(f"{name:22s} {diff:9.3f} {step:9.3f} {same:10.0%} {varies:>21s}")
    print("\nWorking Coral: max diff within 1-2 output steps, same class ~100%.")


if __name__ == "__main__":
    main()
