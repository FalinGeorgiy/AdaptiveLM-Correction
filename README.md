# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)
[![Run the experiments in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/colab.ipynb)

Can a Transformer start with useful predictions before the first gradient update? This project estimates short byte sequences from training files and encodes them in ordinary attention, feed-forward and output weights. You can save the result immediately or continue training with full gradients. The checkpoint needs no lookup table.

**One epoch beat the previous four-epoch recipe on both C/C++ splits.** In 16 paired comparisons on two devices, the new 1.27M-parameter recipe took less time, reduced test loss and improved next-byte accuracy. The gain comes from a better starting point and fewer optimizer steps. Counting and weight construction are included in every timing.

## Progressive training

The [growth study](growth_protocol.md) tests whether the first seven updates can run on a compact network before transferring the learned function to a larger one. Both models predict bytes with the same vocabulary. Try `--mode grow` for the fixed schedule or `--mode grow-auto` to estimate the learning rate on training inputs. The growth modes need at least two batches. Only the final wide checkpoint is saved.

## Measured results

| GPU | Split | Previous → new steps | Median paired speedup | Test bits per byte ↓ | Next-byte accuracy ↑ |
|---|---|---:|---:|---:|---:|
| [Tesla T4](contexts/t4/README.md) | A | 32 → 8 | **2.87×** | 3.2741 → 3.0302 | 46.54% → 51.25% |
| Tesla T4 | B | 32 → 8 | **2.57×** | 3.4388 → 3.1518 | 42.75% → 47.94% |
| [Apple M1](contexts/m1/README.md) | A | 32 → 8 | **3.65×** | 3.2752 → 3.0302 | 46.59% → 51.25% |
| Apple M1 | B | 32 → 8 | **4.01×** | 3.4365 → 3.1518 | 42.66% → 47.94% |

Each row uses four seeds. We divide the previous recipe's full time by the new recipe's full time within each seed, then take the median. Quality scores are means. A win also requires final validation loss at or below the best reference epoch. See the [study plan](context_protocol.md), [implementation](context_init.py) and [raw records](contexts/).

**How much did training add?** On the T4, direct weight construction with zero optimizer updates took 0.125 s on A and 0.130 s on B, including validation. It reached 50.87% and 47.97% accuracy. The uncompressed table alone reached 51.29% and 48.30% and had the lowest test loss on both splits. For short-context prediction on these files, that table is a strong baseline. The network is useful when further gradient training or a standard checkpoint matters.

### AdamW and Muon at matched budgets

[The four-way comparison](contexts/optimizers/README.md) holds architecture, batches and step count fixed. Each run updates all 113.85M parameters for one epoch on the same T4. Muon handles the 96 hidden matrices, with AdamW on the remaining parameters. The [study plan](optimizer_protocol.md) fixes learning rates across starts within each optimizer.

![Comparison of four initialization and optimizer combinations](contexts/optimizers/comparison.svg)

**At these rates, AdaptiveLM + Muon had the highest mean test accuracy and lowest mean test loss on both splits.** It took about 1.5 times as long as AdaptiveLM + AdamW. On B its mean test loss advantage over random + Muon was only 0.0413 BPB, and its validation loss was worse. Accuracy alone hides that difference.

The adaptive AdamW arm deteriorated sharply at the common peak rate of 0.0003. The [earlier pilot](contexts/wide/README.md) at 0.000002 scored better than all four arms using different seeds. This sensitivity makes tuning essential before choosing an optimizer. The repository keeps its original defaults.

### Scaling and transfer

- **[113.85M parameters, trained from scratch](contexts/wide/README.md).** The 16-block network took 11.19 s on A and 11.45 s on B after statistical initialization. Time ratios against the random baseline's first near-best validation epoch were 9.14× and 9.08×. At eight updates the random start was faster per run. It took more epochs to reach its own target. This [pilot](wide_protocol.md) used only one pair per split and different learning rates.
- **[Qwen2.5-Coder-1.5B, frozen weights](contexts/transfer.md).** An external token table improved next-token accuracy from 52.84% to 53.64% on A and from 47.64% to 48.05% on B. This [separate experiment](pretrained_protocol.md) measures inference quality. It uses a different tokenizer, requires a table at inference and provides no evidence of faster pretraining.

**Scope.** Both small splits contain Lua and fmt source code, with 32,768 training targets per epoch. They were used during development. Seeds vary initialization and order on the same files. No trial evaluates functional code correctness, long-context reasoning or the cost of training a production LLM. No training step uses a teacher model or synthetic teacher labels.

## Try it

[Open the GPU notebook in Colab](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/colab.ipynb) and select a T4 runtime. The compact benchmark runs by default. Larger studies are optional. Set `RUN_OPTIMIZERS = True` for the four-way comparison. The notebook uses temporary runtime storage and exports metrics only.

To check the published results offline with Python 3.10 or later, use the standard library alone.

```sh
git clone https://github.com/FalinGeorgiy/AdaptiveLM-Correction.git
cd AdaptiveLM-Correction
python3 verify_reports.py
python3 context_report.py contexts/t4 --json > comparison.json
```

### Train on local files

Use Python 3.12 on Apple silicon. On a compatible Linux GPU, install the matching [MLX CUDA extra](https://ml-explore.github.io/mlx/build/html/install.html#cuda) alongside the pinned requirements.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python corpus.py --data data --download
python local.py train --mode context --limit 256 \
  --train data/train/lua/lstrlib.c data/train/fmt/format-test.cc \
  --valid data/valid/lua/ltablib.c --out example
python local.py evaluate --model example --test data/test/lua/lutf8lib.c
```

Use distinct files for train, validation and test. Each run writes `model.safetensors` and `run.json` in a new directory. This short example uses different windows from the benchmark.

| Mode | Initialization | Default epochs |
|---|---|---:|
| `direct` | Three-byte counts | 0 |
| `context` | Three-byte counts | 1 |
| `wide` | Three-byte counts expanded into 16 blocks | 1 |
| `count` | Previous two-byte method | 4 |
| `wide-auto` | Wide prior with automatic rate calibration | 1 |
| `grow` | Compact training followed by full-width training | 1 |
| `grow-auto` | Progressive training with an estimated rate per size | 1 |
| `full` | Random, CLI default | 12 |

## How the three-byte initialization works

1. **Estimate conditional probabilities.** Keep 87 frequent input bytes and one shared class for the rest. Preserve all 256 output bytes. Smooth each conditional distribution with its shorter suffix. Counts never cross window boundaries.
2. **Spend limited capacity on useful contexts.** Estimate how much better a context predicts its next byte than its shorter suffix. Remove one matching occurrence from the longer context while keeping the parent estimate fixed. Rank by summed log-probability gain.
3. **Encode the selected contexts.** Attention heads read the previous two positions. Markers suppress missing history at row starts. Across six feed-forward blocks, 88 units select single classes, 936 select pairs and 2,048 select triples. Each longer context adds the difference from its shorter representation.
4. **Build the output weights.** Project the centered log probabilities onto 87 directions. A final unused direction equalizes hidden-state norms for LayerNorm. The [standard forward pass](model.py) and checkpoint schema stay unchanged.

## Reproduce the experiments

After preparing the environment and data, run each benchmark in a fresh directory. Add `--require-cuda` to enforce NVIDIA execution. Each study records its environment, data fingerprints, source hashes and timing logs.

```sh
python -m unittest discover -v
python context_bench.py --data data --out reproduction/compact
python context_report.py reproduction/compact
python wide_bench.py --data data --out reproduction/wide
python context_report.py reproduction/wide --wide
python optimizer_bench.py --data data --out reproduction/optimizers
python optimizer_report.py reproduction/optimizers
```

The measured revisions were [6ff7733 for compact](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/6ff77334c8ebce2dfb87a2538b13856b83fdf7b8), [d9b1014 for wide](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/d9b10140b81018be49a3eb9aa575449ec3da7e2b) [d5fd338 for the optimizer study](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/d5fd338d045faac99a9c31b053bef854a9f129d1) and [421aac6 for frozen transfer](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/421aac68e22d37a8bb5a32b9bea1caa797f2f446). The notebook checks out each revision before measuring. The T4 runs used a Colab GPU. The M1 ran on battery during interactive browser use. Load varied, and absolute wall times should be interpreted accordingly. We retained all measured trials.

For the optional frozen check, run `python pretrained.py --data data --out reproduction/transfer.json` in a separate CUDA PyTorch environment with Transformers. The [recorded versions](contexts/transfer.json) include PyTorch 2.14.1+cu130 and Transformers 5.24.1. Only the public safetensors checkpoint and tokenizer files are required.

## Earlier experiments

- [Two-byte count initialization](counts/README.md) compared a four-epoch start with ordinary training. The [protocol](count_protocol.md) and reverse-order controls are preserved.
- [Cached activations and approximate gradients](EXPERIMENTS.md) reduced gradient error but missed the consistent time-to-quality criterion.
- [Balanced batch sampling](sampling/README.md) helped on one split and slowed the other.
- [Contributing](CONTRIBUTING.md) explains how to check changes and report another workload.

The code uses the [MIT License](LICENSE). Lua, fmt and the optional pretrained model are obtained separately and retain their upstream licenses.
