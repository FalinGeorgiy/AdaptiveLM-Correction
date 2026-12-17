# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)
[![Run the depth experiment in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/depth.ipynb)

**Can a 114M Transformer learn faster by training only four layers at first?** AdaptiveLM-Correction studies training schedules for byte prediction on C and C++ source code. The latest PyTorch experiment holds every initial weight fixed within a pair. Earlier MLX studies explore statistical initialization and width expansion. All training runs start from scratch.

[Run on your files](BENCHMARKS.md#train-on-local-files) · [2,048-step results](contexts/stream/README.md) · [4,096 steps and four-block control](contexts/depth/README.md) · [Reproduce the studies](BENCHMARKS.md) · [Earlier research audit](audit/README.md)

## 2,048 updates with identical starting weights

On a Colab Tesla T4, delayed depth took **100.82 s vs 198.70 s** for one pass over 2,097,152 targets. All four paired runs were faster and improved both next-byte loss and accuracy on held-out files and on two other projects.

| Mean across four paired seeds | All layers from step 1 | Delayed depth |
|---|---:|---:|
| Test BPB on SQLite and Protocol Buffers ↓ | 2.01344 | **1.90451** |
| Test accuracy ↑ | 62.70% | **64.54%** |
| Transfer BPB on Zstandard and Dear ImGui ↓ | 3.28902 | **3.22964** |
| Transfer accuracy ↑ | 46.74% | **48.01%** |
| Peak allocated memory | 2.06 GiB | 2.06 GiB |

![Four paired validation trajectories over one pass through unique code windows](contexts/stream/comparison.svg)

Both networks have 16 blocks and 113,849,856 parameters from the start. In **both** arms the final 12 blocks begin as identities. The control updates all 16 immediately. The growth run skips the neutral blocks for 1,536 updates, then trains all 16 for 512 updates. The optimizer keeps the state of the earlier layers. Initial parameter hashes, batch order and starting scores matched in each pair. The maximum measured change in logits at activation was zero.

- **Entire schedule** took 49.3% less wall time. The geometric time ratio was 1.97× (paired 95% t interval 1.90–2.04×). This includes model setup, training and 17 full validation passes. Saving, final testing and common data preparation are separate.
- **Time to 2.50 validation BPB** improved by 3.23×. The threshold was fixed before training. Validation always runs all 16 blocks. At this early crossing the last 12 were still identities in the growth arm.
- **Time to match the reference endpoint** improved by 2.60× on validation, measured retrospectively at 128-update intervals. Test scores are recorded only at the end.

These estimates cover four seeds on a single sample and GPU. Every run had its best recorded validation BPB at the final step. Convergence, gains relative to an independently tuned conventional initialization, large-corpus scaling and program correctness remain untested. The PyTorch runs use a common random start with identity blocks. The eight-byte initializers below are separate experiments.

[Open the GPU notebook](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/depth.ipynb) · [Read intervals and checks](contexts/stream/README.md) · [Download the run ledger](contexts/stream/runs.csv) · [Inspect the raw logs](contexts/stream/runs/)

## 4,096 updates on new projects, including checkpoint I/O

On curl and Abseil, both models saw 4,194,304 targets in one shuffled pass. The growth run used four blocks for 3,072 updates and all 16 for 1,024. The saved 113.85M state dicts had the same shape. Both passed weight fingerprint and validation checks after reloading.

| One new seed on a T4 | All layers from step 1 | Delayed depth |
|---|---:|---:|
| Training and validation | 396.81 s | 198.67 s |
| Including writing, reloading and rescoring | 413.47 s | **214.85 s** |
| Held-out BPB ↓ | 1.94515 | **1.84415** |
| Held-out accuracy ↑ | 64.18% | **66.17%** |

**1.92× through reload** in this one pair, with growth first. Download, common corpus preparation, warm-up and final test scoring are outside this timer. No seed interval is available. See [the full measurements](contexts/depth/README.md) and [the separate protocol](depth_protocol.md).

**Did the extra 12 blocks earn their cost?** At this budget the [four-block control](contexts/depth/README.md) finished in **146.82 s** through reload with **1.83395 test BPB and 66.30% accuracy**. It trained 28.83M active parameters and kept the other blocks as identities. It had lower validation BPB than delayed depth at each of the eight checks after the switch. This exploratory run came last, with one seed. The evidence supports spending fewer updates at full depth. It leaves open whether enabling more blocks eventually helps.

### Can a smaller step for the new blocks prevent the temporary loss increase?

A [validation-only follow-up](contexts/fork/README.md) split one training run into three continuations at update 3,072. All three started from the exact same weights, optimizer state and loss scaler. The ramp kept validation BPB below its pre-switch value at the first check. It improved the final BPB from 1.67911 to 1.67268 compared with immediate activation. Keeping four blocks active throughout still achieved the lowest BPB (1.66734) in the least time. This is one shared prefix on a fresh seed. A longer experiment needs to establish when the extra capacity pays for itself.

![Three continuations from identical weights and optimizer state](contexts/fork/comparison.svg)

## Try delayed depth on your files

Use a CUDA installation of PyTorch and NumPy. Prepare distinct training, validation and test files. The example runs the growth schedule once. Use `--arm both` in a fresh directory for a local comparison with the same initialization.

```sh
python depth_train.py --arm grow --seed 1234 \
  --train corpus/train/*.c corpus/train/*.cc \
  --valid corpus/validation/*.cc \
  --test corpus/test/*.cc --out reproduction/my-model
```

This saves `grow.pt` and verifies it after reloading. The [training guide](BENCHMARKS.md#train-on-local-files) covers input limits, evaluation, and loading weights. The simplest way to reproduce the public runs is [the depth notebook](depth.ipynb). For a longer study, compare all three schedules with a separately tuned full-depth baseline and a stopping rule fixed on validation data.

## Earlier MLX experiments with width expansion

**Changing the initialization and training schedule together beat the earlier baseline in all four pairs. With identical initialization, progressive training missed the quality criteria.** All runs below use AdamW for 96 updates on the same 1,024 C and C++ training windows. Each pair gets the same batch stream and ends at 113,849,856 parameters. The three experiments use different test files. Read across each row.

| Four pairs per experiment on one T4 | Mean fit seconds | Time ratio | Test BPB change ↓ | Test accuracy change ↑ | Strict wins |
|---|---:|---:|---:|---:|---:|
| [F · Four-byte full width vs eight-byte growth](contexts/horizon/recipes.md) | 114.03 → 34.37 | 3.32× | −0.01810 | +0.967 pp | 4/4 |
| [E · Eight bytes for both](contexts/horizon/extended.md) | 113.30 → 34.25 | 3.31× | −0.00192 | −0.076 pp | 0/4 |
| [D · Four bytes for both](contexts/horizon/README.md) | 113.93 → 61.23 | 1.86× | +0.03087 | −0.233 pp | 0/4 |

A strict win requires less time, no higher validation or test bits per byte (BPB), and no lower test accuracy. Ratios are geometric means. Accuracy changes are percentage points. The timers include model construction and 13 validation passes. See the [complete ledger](contexts/horizon/runs.csv) and [separate save and reload check](contexts/horizon/checkpoint.md).

### What the improvement buys

The new recipe initializes a 12M model from up to eight bytes of training history, takes 80 compact updates, transfers the predictor and takes 16 full-width updates. Both arms of F apply a 0.80 multiplier to the output logits. Test accuracy rose from 51.51% to 52.48%. The paired 95% t interval for the time ratio was 3.28–3.36×. Growth cut the estimated training matrix work by 74.6%. Peak MLX memory stayed near 7.2 GiB.

**The validation advantage was already present before training.** On F the new model started 0.08140 BPB ahead on validation. The lead narrowed to 0.06313 by step 96. The first full-size measurement after expansion beat the best validation score of the earlier recipe in 24.82–25.22 s. The previous recipe missed the fixed 2.640 target in all four trials.

![Validation loss at equal output scale and different initializations](contexts/horizon/recipes.svg)

### What happens with a stronger reference

With the eight-byte start on both sides (E), the full-size reference reached 2.590 validation BPB in 12.60–13.89 s. Every growth run crossed that threshold while still compact and lost the advantage before expanding. All four ended with lower test accuracy than full width. The test loss difference was inconclusive (paired 95% t interval −0.01467 to +0.01083 BPB). The 12M control took 16.14 s and scored 2.82200 test BPB with 56.731% accuracy. Growth scored 2.82196 BPB with 56.727% accuracy.

![Paired validation trajectories at equal initialization](contexts/horizon/extended.svg)

Each E arm had its best mean validation loss at step eight. All 12 fits ended above their starting loss. The 393,216 processed targets include three passes over a small, repeated dataset. These experiments cannot establish faster convergence on a large corpus. A useful next test would compare against a tuned early-stopping reference on a fresh stream of unique training windows from new projects.

[Run the three-epoch experiments](BENCHMARKS.md#three-epoch-experiments) in Colab or locally. The earlier studies follow below.

## Seven compact updates and one wide update

The reference runs eight AdamW updates at 113.85M parameters. The growth schedule takes seven at 1.27M parameters, expands the trained network and takes one at 113.85M. Both use the same ordered batches, learning rate and final architecture.

On a Tesla T4, the median paired time ratios were **2.61× on A, 2.60× on B and 2.76× on C** versus full width at the same fixed rate. Growth was faster in six pairs. Four also matched or improved validation loss, test loss and accuracy. The other two lost accuracy.

![Full-width and progressive training on three C and C++ splits](contexts/growth/comparison.svg)

**The stronger comparison failed the quality criterion.** In [ten new paired runs on C](audit/README.md), growth took 4.21 s versus 11.53 s for calibrated full width. Validation loss increased by 0.0071 bits per byte (paired 95% interval +0.0032 to +0.0109). No pair passed all four checks. Keeping the compact model took 0.43 s and gave better mean test loss and accuracy than growing it. The compact model ran third in each block.

The timer includes initialization, any rate probes, expansion and validation. It excludes data downloads, test scoring and checkpoint I/O. The initial study has two seeds per split. All these fits use 32,768 training targets per run. This measures **time to an early checkpoint**. It does not establish faster convergence, lower production training costs or better generated programs.

## Compare the MLX schedules on your code

[Open in Colab](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/colab.ipynb) and select a T4 runtime. Set `RUN_GROWTH = True` to reproduce the 24-run study on public files. The smaller initialization benchmark runs by default.

For local experiments, use Python 3.12 on Apple silicon or a compatible [MLX CUDA environment](https://ml-explore.github.io/mlx/build/html/install.html#cuda). The following example downloads the public Lua and fmt archives and checks their hashes. Skip the download if you already have three distinct sets of files.

```sh
git clone https://github.com/FalinGeorgiy/AdaptiveLM-Correction.git
cd AdaptiveLM-Correction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# On Linux with CUDA 13, also run the next command. Use cuda12 for CUDA 12.
# python -m pip install 'mlx[cuda13]==0.32.5'
python corpus.py --data data --download

python compare.py --limit 256 \
  --train data/train/lua/lstrlib.c data/train/fmt/format-test.cc \
  --valid data/valid/lua/ltablib.c data/valid/fmt/compile-test.cc \
  --test data/test/lua/lutf8lib.c data/test/fmt/chrono-test.cc \
  --out reproduction/comparison.json
```

Replace the paths with your own files. [The comparison tool](compare.py) removes duplicate 129-byte windows, runs the schedules in both orders and prints time, test loss, accuracy and missed checks. Add `--auto` to calibrate both schedules. The JSON contains measurements and hashes. Source text, file paths and model weights stay out of the report. The example uses different windows from the published results.

### Compare longer schedules

Use the same files as above and a fresh output path. To compare eight-byte full width with late expansion, add `--extended --epochs 3` to the comparison command. Use `--recipes --epochs 3` for the whole-recipe comparison with four-byte full width. Both schedules include the output multiplier. The number of updates per epoch is the number of retained training windows divided by 32. For 96 updates over three epochs, provide at least 1,024 unique training windows and set `--limit 1024`.

Optionally specify `--target-bpb` **before** running the comparison. Pick a value from your own development data. Only full-size validation points count toward this threshold. A missed threshold is recorded as `null`. The two-seed summary checks final loss, accuracy and training time independently of this diagnostic. Use fresh test files after making development choices.

### Save a model

```sh
python local.py train --mode grow --limit 256 \
  --train data/train/lua/lstrlib.c data/train/fmt/format-test.cc \
  --valid data/valid/lua/ltablib.c --out example
python local.py evaluate --model example --test data/test/lua/lutf8lib.c
```

The suffix and extended options default to three epochs. Set `--epochs` to change this. The output scale is included in the exported weights. Choose a new output directory. The standard loader uses `model.safetensors` and `run.json`. Growth needs at least 64 distinct training windows and enough memory for a full-width update. The seven-to-one schedule applies at 256 training windows. For other sizes, the compact stage gets the first seven eighths of the updates, rounded down.

| Mode | What it produces |
|---|---|
| `direct` | A compact checkpoint from training counts with no gradient updates |
| `context` | A compact checkpoint after one epoch |
| `wide` / `wide-auto` | A 16-block checkpoint trained at full width for one epoch |
| `grow` / `grow-auto` | The same final architecture after progressive training |
| `suffix-wide` / `suffix-middle` / `suffix-late` | Four-byte initialization. Start at full width or expand after one half or five sixths of the updates |
| `extended-wide` / `extended-late` | Eight-byte initialization and a 0.80 output multiplier. Start at full width or expand after five sixths of the updates |
| `suffix-compact` / `extended-compact` | Keep the 4.90M or 12.00M predictor throughout |
| `count` / `full` | Earlier two-byte and random-start baselines. The CLI defaults to `full` |

## How the MLX initialization works

1. **Estimate the next byte.** [Training counts](context_init.py) rank two- and three-byte contexts by the predictive improvement over shorter suffixes. Attention reads recent positions and the feed-forward layers encode the corrections.
2. **Transfer the predictor.** [The expansion](grow.py) copies the trained normalization, attention, embeddings and projections. Extra residual branches start with zero output. The code checks the logits before and after the switch, then checks that each new feed-forward output matrix changed. One update cannot establish useful feature learning.
3. **Optionally estimate the learning rate.** [A training-only probe](growth_train.py) measures how far a tentative AdamW step moves the output distribution. The optimizer rescales that step using the same gradient and moments.

## Evidence and limits

[Audit the raw comparisons](audit/README.md) · [Inspect all paired contrasts](audit/paired.csv) · [See first-step interventions](audit/first_step.csv) · [Read the replication plan](replication.md)

| Question | Experiment |
|---|---|
| Does one epoch beat our previous four-epoch recipe? | [Compact T4](contexts/t4/README.md) and [M1](contexts/m1/README.md) runs won all 16 matched pairs. The standalone count table still achieved slightly lower test loss. |
| Does the optimizer matter? | [AdamW and Muon](contexts/optimizers/README.md) behaved very differently at the tested rates. The statistical start was sensitive to the AdamW learning rate. |
| Does this help an existing code model? | [Frozen Qwen2.5-Coder-1.5B](contexts/transfer.md) gained 0.80 and 0.41 percentage points in next-token accuracy with an external table. This separate inference experiment kept the weights fixed. |

Run `python3 verify_reports.py` from the checkout to check file hashes and rebuild the published reports with the Python standard library alone. The [benchmark guide](BENCHMARKS.md) includes the measured revisions, protocols, prior work and negative results.

[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE). Downloaded corpora and model files retain their upstream licenses.
