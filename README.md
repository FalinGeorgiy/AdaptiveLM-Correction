# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)

How much training time can a small Transformer save if its first weights already encode common byte sequences? This repository contains an MLX implementation, a paired benchmark and the logs needed to check the results offline. All models learn from source code without teacher outputs or pretrained weights.

**On the two code splits tested here, the four-epoch recipe reached better held-out quality in less time in all eight pairs.** The median paired time ratio was **2.40× on A** and **1.49× on B**. The baseline uses the same 1.27M-parameter architecture with random initialization. The new recipe includes a pass over training data to set the initial weights, uses a lower learning rate and takes 32 optimizer steps instead of 96.

![Time to target and test loss on both splits, including statistical controls](counts/comparison.svg)

[Results by seed](counts/README.md) · [Study plan](count_protocol.md) · [Implementation](count_init.py) · [Earlier experiments](EXPERIMENTS.md)

## Read the result

The timer charges the candidate all four epochs, including count collection, weight construction and validation. The baseline gets credit for its first validation score within 0.03 bits per byte (BPB) of its own best. We calculate each ratio within a seed, then take the median. For quality, each candidate must match or beat the baseline's **best validation BPB** and its **final test BPB and accuracy** with zero tolerance.

| Split | Test BPB, full → count ↓ | Next-byte accuracy, full → count ↑ | Strict wins |
|---|---:|---:|---:|
| A | 3.8733 → 3.2807 | 32.88% → 46.41% | 4/4 |
| B | 3.9301 → 3.4430 | 31.51% → 42.78% | 4/4 |

**The count table explains much of the gain.** Even before optimization, the initialized network beat the trained random baseline on these files. The standalone table had slightly lower test loss than the trained count model on A and a clearer advantage on B (3.3701 vs. 3.4430 BPB). The trained network had higher top-1 accuracy on both splits. For a task judged only on BPB here, the table is a strong, inexpensive alternative.

These results concern training to a quality target on one Apple M1. They do not establish that each optimizer step runs faster. Both small splits contain C and C++ source from Lua and fmt, with 32,768 training targets per epoch. They were used during development. Seeds change the order and initial weights, not the projects. The benchmark does not measure large-model scaling or the correctness of generated code.

## Check the evidence without a GPU

Clone the repository and rebuild the reports with Python 3.10 or later. These commands use only the standard library. The recorded data is already in the repository.

```sh
git clone https://github.com/FalinGeorgiy/AdaptiveLM-Correction.git
cd AdaptiveLM-Correction
python3 verify_reports.py
python3 count_report.py counts --json > comparison.json
```

## Train a model on Apple silicon

The measured environment used Python 3.12, MLX 0.32.5 and NumPy 2.5.5. The download command checks both source archive hashes. You can substitute separate local files for training, validation and testing.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python corpus.py --data data --download
python local.py train --mode count --limit 256 \
  --train data/train/lua/lstrlib.c data/train/fmt/format-test.cc \
  --valid data/valid/lua/ltablib.c --out example
python local.py evaluate --model example --test data/test/lua/lutf8lib.c
```

The example shows the CLI on a few files. The published benchmark uses different, balanced windows. Choose a new output directory for each run. Training writes `model.safetensors` and `run.json`. The usual model loader only needs those files. Mode `count` defaults to four epochs. The CLI keeps `full` as its default for other datasets. Use the paired benchmark below for timing.

## How the initialization works

1. **Count transitions inside training windows.** Keep 87 frequent input bytes and an extra class for the rest. Output probabilities still cover all 256 byte values. Smooth each conditional distribution with its shorter-context distribution.
2. **Read the previous byte.** The first attention head uses positional queries rotated back by one position. A causal mask prevents looking ahead. The first position has a special marker that suppresses two-byte contexts.
3. **Encode frequent contexts.** The first feed-forward layer has 512 units. Of these, 88 select the current byte class and 424 select frequent pairs. The pair units apply corrections to the shorter-context representation.
4. **Initialize the readout.** A truncated singular value decomposition factors the centered log probabilities into hidden states and output weights. An unused readout direction equalizes the state norms for LayerNorm. The remaining residual blocks start as identity mappings. All weights are trainable.

The implementation targets this repository's 128-wide, 128-position byte model with four attention heads. Counts are temporary. The network uses the same [forward pass](model.py), parameter shapes and checkpoint format as the baseline. No lookup table accompanies the trained model.

## Reproduce the benchmark

After preparing the environment and data, run the following from the repository root. Runs resume from completed files in their output directories. Use new directories if the code or inputs change.

```sh
python -m unittest discover -v
python count_bench.py --data data --out reproduction/counts
python count_bench.py --data data --out reproduction/counts/repeat --repeat
python count_report.py reproduction/counts > reproduction/counts/README.md
python count_report.py reproduction/counts --svg > reproduction/counts/comparison.svg
```

[The measured revision](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/7d57dcc5308fe91e0f6c32e0244cad2065dd49d4) predates the reverse-order repeat option and a guard against a zero norm on perfectly uniform input. The guard produced byte-identical initialization arrays on both published splits. The [manifest](counts/manifest.json) records the source hashes at measurement time.

Device load varied during the main experiment. A local CPU test ran alongside part of it and the laptop switched to battery power near the end. We retained all runs. The [separate timing check](counts/README.md#separate-timing-check) repeats the last seed from each split in reverse order without simultaneous local tests. These additional pairs passed at 2.10× on A and 2.23× on B. They do not enter the main medians.

## Other experiments

- [Cached activations and approximate gradients](EXPERIMENTS.md) reduced gradient error but missed the consistent time-to-quality criterion.
- [Balanced batch sampling](sampling/README.md) used fewer training positions. It helped on one split and slowed the other.
- [Contributing](CONTRIBUTING.md) explains how to check changes and report another workload.

The code uses the [MIT License](LICENSE). Lua and fmt sources are downloaded separately and retain their upstream licenses.
