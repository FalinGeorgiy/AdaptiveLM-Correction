# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)
[![Run the experiments in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/colab.ipynb)

**Train a small byte Transformer, then move its learned weights into a larger one.** AdaptiveLM-Correction is an MLX research project for testing how quickly a model can start making useful predictions on source code. It builds the first weights from your training files. No pretrained checkpoint or teacher is required.

[Try it on your code](#compare-on-your-code) · [Read the research audit](audit/README.md) · [See the initial study](contexts/growth/README.md) · [Reproduce the studies](BENCHMARKS.md) · [Inspect the transfer](grow.py)

## Three epochs at a final size of 113.85M

**The same eight-byte initialization at both sizes** gave a 3.31× time ratio over 96 updates on a Tesla T4. Training at full size took 113.30 s. Growing after 80 updates took 34.25 s. [All four pairs](contexts/horizon/extended.md) lost some test accuracy (mean −0.076 percentage points). The change in test loss was inconclusive (−0.00192 BPB, paired 95% t interval −0.01467 to +0.01083). Staying at 12M parameters took 16.14 s, with almost identical test scores to growth.

![Paired validation trajectories at equal initialization](contexts/horizon/extended.svg)

**More steps hurt validation loss here.** In all three arms, the best average validation loss came at step eight. Every run ended above its initial loss. Only the full-width reference reached 2.590 BPB as a 113.85M model, taking 12.60–13.89 s. The growth run first crossed the threshold while still compact and lost that advantage before expanding.

The [four-byte experiment](contexts/horizon/README.md) expanded a 4.90M model halfway through 96 steps. It finished in 61.23 s vs 113.93 s on a Tesla T4. Test loss rose by 0.03087 BPB and accuracy fell by 0.233 percentage points. The full-width model reached 2.740 validation BPB in 12 to 22 s. Growth missed it on all four seeds.

[Run the three-epoch experiments](BENCHMARKS.md#three-epoch-experiments) in Colab or locally. A complete three-epoch run processes 393,216 byte targets from 1,024 training windows. These experiments test short schedules on C and C++ source files. They cannot establish faster convergence on a large corpus.

## Seven compact updates and one wide update

The reference runs eight AdamW updates at 113.85M parameters. The growth schedule takes seven at 1.27M parameters, expands the trained network and takes one at 113.85M. Both use the same ordered batches, learning rate and final architecture.

On a Tesla T4, the median paired time ratios were **2.61× on A, 2.60× on B and 2.76× on C** versus full width at the same fixed rate. Growth was faster in six pairs. Four also matched or improved validation loss, test loss and accuracy. The other two lost accuracy.

![Full-width and progressive training on three C and C++ splits](contexts/growth/comparison.svg)

**The stronger comparison failed the quality criterion.** In [ten new paired runs on C](audit/README.md), growth took 4.21 s versus 11.53 s for calibrated full width. Validation loss increased by 0.0071 bits per byte (paired 95% interval +0.0032 to +0.0109). No pair passed all four checks. Keeping the compact model took 0.43 s and gave better mean test loss and accuracy than growing it. The compact model ran third in each block.

The timer includes initialization, any rate probes, expansion and validation. It excludes data downloads, test scoring and checkpoint I/O. The initial study has two seeds per split. All these fits use 32,768 training targets per run. This measures **time to an early checkpoint**. It does not establish faster convergence, lower production training costs or better generated programs.

## Compare on your code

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

## How it works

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
