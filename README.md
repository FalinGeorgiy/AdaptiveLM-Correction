# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)
[![Run the depth experiment in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/depth.ipynb)

AdaptiveLM-Correction tests when a Transformer needs all its layers. We train from scratch on C and C++ source files and measure how well the model predicts the next byte.

**In one 4,096-step run at 114M parameters, starting with four blocks saved 48% of GPU time and improved test accuracy by 1.99 percentage points compared with training all 16 blocks from the start.** Keeping just four blocks active for the whole run was faster still and scored slightly better. The open question is when the extra layers start to earn their cost.

[Run in Colab](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/depth.ipynb) · [Train on your files](BENCHMARKS.md#train-on-local-files) · [Reproduce the studies](BENCHMARKS.md) · [Research audit](audit/README.md)

## 4,096 steps on one Tesla T4

One pass over curl and Abseil covered 4,194,304 prediction targets. All three schedules started with the same 113,849,856 weights, batch order and AdamW settings. The last 12 blocks initially passed their input through unchanged. Delayed depth skipped those blocks for 3,072 steps, then trained all 16 for 1,024 steps without resetting the optimizer.

| Active blocks during training | Fit time | Through verified reload | Test bits per byte ↓ | Test accuracy ↑ |
|---|---:|---:|---:|---:|
| 16 from the start | 396.81 s | 413.47 s | 1.94515 | 64.180% |
| 4 → 16 | 198.67 s | 214.85 s | 1.84415 | 66.171% |
| 4 throughout | **132.69 s** | **146.82 s** | **1.83395** | **66.299%** |

The **1.92× speedup** covers setup, training, validation, saving the weights, reloading them and repeating validation. It excludes shared data preparation, warm-up and final test scoring. The four-block control trained 28.83M active parameters. All three checkpoints contain 16 blocks. This was one seed in a fixed order, with the exploratory four-block control last.

Delayed depth saved 198.62 seconds (0.055 GPU-hours) on one T4. Peak allocated memory stayed at 2.08 GiB for both 16-block schedules. This measures a fixed amount of training. We have yet to measure GPU count requirements, time to convergence or the quality of generated programs.

[Full results and raw logs](contexts/depth/README.md) · [Protocol](depth_protocol.md)

## 2,048 steps across four seeds

At 2,048 steps on SQLite and Protocol Buffers, delayed depth beat full depth on time, test loss and accuracy in **all four paired seeds**. It also improved both quality metrics on two unseen projects, Zstandard and Dear ImGui.

| Mean across four seeds | 16 from the start | 4 → 16 |
|---|---:|---:|
| Fit time including validation, excluding saving | 198.70 s | **100.82 s** |
| Test bits per byte ↓ | 2.01344 | **1.90451** |
| Test accuracy ↑ | 62.696% | **64.544%** |
| Unseen projects, bits per byte ↓ | 3.28902 | **3.22964** |
| Unseen projects, accuracy ↑ | 46.735% | **48.012%** |

The geometric mean speedup was **1.97×** (paired 95% t interval 1.90–2.04×). Each run saw 2,097,152 targets. These four pairs share a corpus and GPU. Both schedules used the same identity initialization for the upper blocks. A separately tuned model with random initialization in every block remains an important baseline.

![Validation loss by elapsed time and update for four paired seeds](contexts/stream/comparison.svg)

[Confidence intervals and timing](contexts/stream/README.md) · [Run ledger](contexts/stream/runs.csv) · [Raw logs](contexts/stream/runs/)

## When should more blocks start training?

In a [validation-only follow-up](contexts/fork/README.md), three continuations shared the exact weights, AdamW state and remaining batches at step 3,072. Warming up the new blocks over 128 updates prevented the initial loss increase. At step 4,096, validation loss was 1.67911 bits per byte with immediate activation, 1.67268 with warm-up and **1.66734** with four blocks throughout.

**Next test at 114M and 303M.** The [8,192-step protocol](auto_protocol.md) compares full depth, four blocks and automatic activation on 8,388,608 targets from Git and RocksDB. The automatic schedule adds blocks only when progress slows on a separate validation split. If the switch never fires, the run counts as a four-block result. The protocol reserves independent files to check whether the extra depth helps.

[Run the 8,192-step study in Colab](https://colab.research.google.com/github/FalinGeorgiy/AdaptiveLM-Correction/blob/main/online.ipynb) · [Local instructions](BENCHMARKS.md#automatic-activation-at-114m-and-303m)

## Reproduce the 4,096-step comparison

In [Colab](depth.ipynb), enable `RUN_LARGER` and `RUN_FOUR`. To run locally, use a fresh clone, a CUDA build of PyTorch and NumPy. Run both schedules and the four-block control on the same data. The checkpoints need about 1.4 GB of temporary storage.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python depth_train.py --download --data data --out reproduction/depth
python depth_train.py --data data --arm four --out reproduction/depth/four
python stream_check.py reproduction/depth --data data --larger
python depth_report.py reproduction/depth
```

For your own data, follow the [local training guide](BENCHMARKS.md#train-on-local-files). To verify the archived measurements without a GPU, run `python3 verify_reports.py` with Python 3.10 or later. It checks hashes and rebuilds the published reports.

## Earlier experiments

The PyTorch depth studies above use a shared initialization. The earlier MLX experiments investigate statistical initialization from byte counts and expanding the width of a trained network.

| Question | Finding |
|---|---|
| Can changing width and initialization together help? | [The combined recipe](contexts/horizon/recipes.md) ran 3.32× faster and passed all four pairs at 96 updates. It already led on validation before training. |
| Does width expansion alone preserve quality? | With [eight-byte](contexts/horizon/extended.md) or [four-byte](contexts/horizon/README.md) initialization on both sides, none of the eight pairs met all quality and timing criteria. |
| Did the early speedup survive a stronger baseline? | The [eight-step study](contexts/growth/README.md) passed four of six pairs. The [calibrated replication](audit/README.md) passed zero of ten. |
| Does the optimizer matter? | [AdamW and Muon](contexts/optimizers/README.md) differed at the tested learning rates. The statistical initialization was sensitive to the AdamW rate. |
| Can a byte table help an existing model? | A separate [frozen Qwen2.5-Coder-1.5B experiment](contexts/transfer.md) measured gains of 0.80 and 0.41 percentage points in next-token accuracy at inference. |

<details>
<summary>Run the earlier MLX experiments and save a checkpoint</summary>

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

</details>

[Initialization code](context_init.py) · [Width expansion](grow.py) · [Replication plan](replication.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

Downloaded corpora and model files retain their upstream licenses.
