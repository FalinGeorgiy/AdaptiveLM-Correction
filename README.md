# AdaptiveLM-Correction

[![Verify](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)

AdaptiveLM-Correction tests when a Transformer needs all its layers. We train from scratch on C and C++ source files and measure how well the model predicts the next byte.

**Growth from eight to twelve blocks missed the joint quality target on all four fresh seeds.** Fixed ten finished sooner and had lower final BPB than growth in all four comparisons. [Prespecified study](prefix_protocol.md) · [Results and clock curves](contexts/prefix/README.md)

[Colab setup](BENCHMARKS.md#private-colab-setup) · [Train on your files](BENCHMARKS.md#train-on-local-files) · [Reproduce the studies](BENCHMARKS.md) · [Research audit](audit/README.md)

## Which depth is fastest for a given accuracy allowance?

In the [four-seed screen](contexts/prefix/README.md), each run used 6,144 updates and 50,331,648 C/C++ byte predictions. Only fixed twelve reached the prespecified joint target of ≤ 1.65 BPB and ≥ 69% accuracy, on three seeds. The first 2,048 updates of fixed eight and growth produced matching weight hashes on every seed. After activation, growth had higher time-averaged BPB than fixed eight and ten across each pair's shared observation window on all four seeds.

| Active blocks | Median verified pass s | Median final BPB | Median final accuracy | Worst loss vs best fixed accuracy (pp) |
|---|---:|---:|---:|---:|
| 4 | 22.48 | 1.7492 | 66.675% | 2.484 |
| 6 | 30.69 | 1.7001 | 67.688% | 1.413 |
| 8 | 39.84 | 1.6626 | 68.315% | 0.775 |
| 10 | 47.55 | 1.6472 | 68.681% | 0.696 |
| 12 | 56.88 | 1.6267 | 68.968% | 0.079 |
| 8 → 12 | 51.55 | 1.6579 | 68.411% | 0.739 |

An [exploratory allowance of two percentage points](contexts/prefix/tolerance.md) was added after the study began. With that accuracy constraint alone, fixed six was fastest on each seed. Its median paired pass ratio against twelve was 1.865×. It missed 1.65 BPB on every seed. Keeping the BPB limit and lowering the accuracy threshold to 67% gave four hits for twelve, three for ten and none for growth.

These are active prefixes of one resident model with shared hyperparameters. Each seed used the same initial weights, CUDA Graphs, data order and one GPU across all six variants. No new test data were scored. Selecting a depth from these results requires a separate replication for validation.

## Repeatability at 303M

**Weights diverged before CUDA graph capture.** In [twelve controlled 48-update runs](contexts/prefix/attention.md), the two eager repeats already disagreed after the first default update. Recording starts at update nine. Repeating only the attention operation gave identical outputs but different gradients on the 256-dimensional heads. Forcing math attention alone restored agreement between eager and graph runs. Enabling deterministic algorithms with the cuBLAS setting also restored agreement. Compare hashes within each condition. The two conditions do not produce the same weights as each other.

The audit found no stale batches, LR updates or optimizer counters. The 512-dimensional head probe also varied on default backward passes, but the full 1B model was not retested. [Reproduction commands](replay_followup.md) · [Frozen depth comparison](prefix_protocol.md)

## Systems check through one billion parameters

**The 1B run took 93.32 s at full depth and 64.80 s with forced growth through checkpoint verification (1.44×).** This is a fixed-workload systems measurement on one seed. There is no evidence here of a gain in time to matched quality. These byte Transformers each saw 196,608 training predictions, with 8,192 development predictions per check. Both schedules use CUDA Graphs.

| Size | Full through reload s | Growth through reload s | Time ratio | Updates only, full / growth s | Estimated work ratio |
|---|---:|---:|---:|---:|---:|
| 114M | 10.44 | 8.69 | 1.20× | 5.48 / 3.62 | 1.60× |
| 303M | 25.47 | 20.26 | 1.26× | 12.64 / 7.67 | 1.71× |
| 1B | 93.32 | 64.80 | 1.44× | 36.27 / 22.21 | 1.67× |

Half the 192 updates used four active blocks and half used all blocks. For step times t4 and tFull the expected update ratio before switch overhead is 2 / (1 + t4 / tFull). The final column substitutes estimated dense work for measured step time. Moving from 16 to 24 and then 20 total blocks changes this ratio mechanically. Shared startup, downloads, warm-up and CPU base creation are excluded.

The [raw results](contexts/replay/scale.md) include all score differences. A single seed cannot separate those differences from run variability or establish their sign in expectation. No fixed shallow control ran here. Initial hashes matched within each size. Final hashes between eager and graph execution agreed at 1.4M and 114M and differed at 303M and 1B. [Design](replay_scale.md) · [Next experiments](replay_followup.md)

## Ten depth policies with CUDA Graphs

**Only full depth reached the joint development target**, on two of three fresh seeds. Across [30 matched runs](contexts/replay/depth.md), automatic growth reduced median pass time from 58.17 to 37.61 seconds but lost an average 2.18 accuracy points in paired comparisons. The lookahead controller kept four blocks at all nine decisions. Its final hashes matched fixed four on all seeds, with extra probing cost.

Full depth led four at equal steps from step 768 through the end on each seed. At the end of their shared clock window, four still led on both metrics. These independent curves do not identify a profitable switch. [Paired uncertainty and equal-work comparisons](contexts/replay/depth.md#when-does-full-depth-lead) · [Controller protocol](replay_depth.md)

![Ten depth schedules and verified outcomes](contexts/replay/depth.svg)

## Full-depth CUDA graph replay

**Three [fresh paired seeds](contexts/replay/README.md) reproduced the full-depth execution gain.** All 72 segment checks and each pair of final weight hashes matched. Median verified pass time on an RTX A6000 was 130.86 s for eager CUDA and 56.43 s for graph replay. Paired pass ratios were 4.137×, 2.318× and 2.319×. Graph replay reached the joint target 2.314× and 2.304× faster in the two pairs with hits. Both arms missed in the remaining pair. These are development results on one small model, with substantial variability in eager timing.

![Three fresh execution pairs](contexts/replay/pairs.svg)

**Original pilot.** [CUDA graph replay](contexts/small/graphs.md) took 56.74 s versus 263.14 s for matched eager execution (4.638× per pass). The final weights had identical SHA-256 fingerprints. All 24 training-loss segments, development BPB and accuracy checks matched. Both runs trained the same twelve blocks for 6,144 updates on one RTX A6000 with the learning rate stored on the device. Timing includes capture and checkpoint verification.

This is an execution result on one 1.40M model and one seed, with graph first. Both ended at 1.622519 BPB and 68.835% accuracy, short of the 69% target. The original scalar-rate reference reached that target with different weights. No speed ratio to the joint target is available for this pair. [Protocol](small_graph.md) · [Code](small_replay.py) · [Measurements](contexts/small/graphs.log)

## Small models, 50.33 million byte predictions

**Neither [growth schedule](contexts/small/growth.md) reached the joint target.** Staged growth finished a pass in 154.26 seconds at 1.722847 BPB. Late growth took 109.28 seconds at 1.733346 BPB. Full depth took 242.59 seconds at 1.609052 BPB. These shorter pass times do not establish a speedup at matched quality.

[Warming newly enabled blocks independently](contexts/small/local.md) improved staged BPB slightly but missed the target. An earlier switch after 512 updates also missed, reaching 1.688988 BPB and 67.938% accuracy.

The [four fixed depths](contexts/small/depths.md) share starting weights and the same C/C++ stream. Only 12 blocks met the joint development target of 1.65 BPB and 69% accuracy. The verified checkpoint took 210.12 seconds. Four blocks led at the end of the common clock window. These are prefixes at one width, with no independent per-depth tuning yet.

[Paired probes](contexts/small/forks.md) compared staying with activating the next blocks at three common states. All short and longer decisions favored staying. An always-stay rule would have matched them. The diagnostic took 62.06 seconds in probes alone. No test scores were used. See the [design](small_protocol.md), [timing calculation](contexts/small/budget.md) and [replication plan](small_search.md).

## Automatic activation over 8,192 steps

The 8,192-step automatic schedule at 114M saved 35.15% through checkpoint verification but missed the quality requirement. Four active blocks finished fastest.

On one Tesla T4, each schedule saw 8,388,608 next-byte targets from Git and RocksDB. The controller used separate files to decide when to enable more blocks. The watch set measured progress independently. Test scoring began after all three runs finished.

| 114M resident parameters | Seconds through reload | Test bits per byte ↓ | Test accuracy ↑ |
|---|---:|---:|---:|
| 16 blocks from the first update | 779.97 | **1.328937** | 73.570% |
| Auto, 4 → 16 after step 4,096 | 505.83 | 1.334987 | 73.484% |
| 4 active throughout | **254.13** | 1.332317 | **73.582%** |

The 16-block run briefly led four in watch loss. It never maintained the required lead of 0.005 bits per byte with no lower accuracy for three checks. Auto missed that criterion as well. At all 16 checks after the switch it had higher watch loss than four. Repeated checks share one seed and training stream. The loss of 0.086 test accuracy percentage points vs full depth fails the strict rule. Its size relative to run-to-run variation is unknown.

![Independent watch loss by time and update, and the difference from four blocks](contexts/online114/comparison.svg)

[8,192-step report](contexts/online114/README.md) · [Study design](auto_protocol.md) · [Grid CSV](contexts/online114/curve.csv) · [Notebook](online.ipynb)

**The [303M trial](contexts/online303/README.md) was interrupted.** Colab exhausted its free GPU quota during the first arm. The last visible record is update 3,328. That trial produced no valid test result or acceleration estimate. Use the [restartable quality runner](BENCHMARKS.md#resume-a-quality-run-after-a-disconnect) for future jobs with a persistent checkpoint directory.

A [separate compact model screen](contexts/capacity-pilot/README.md) completed one of four planned seed pairs before stopping. Eight physical blocks led four at equal updates from step 2,560 on that pair. Four reached the fixed validation target in less time. The final test remained sealed.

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

The [8,192-step protocol](auto_protocol.md) separates slowing progress from evidence of a benefit. The first can trigger activation. Only a separate comparison against continued four-block training tests the second. If the switch never fires, the run counts as a four-block result.

[8,192-step notebook](online.ipynb) · [Local instructions](BENCHMARKS.md#automatic-activation-at-114m-and-303m)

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

[Upload the earlier notebook](BENCHMARKS.md#private-colab-setup) and select a T4 runtime. Set `RUN_GROWTH = True` to reproduce the 24-run study on public files. The smaller initialization benchmark runs by default.

For local experiments, use Python 3.12 on Apple silicon or a compatible [MLX CUDA environment](https://ml-explore.github.io/mlx/build/html/install.html#cuda). The following example downloads the public Lua and fmt archives and checks their hashes. Skip the download if you already have three distinct sets of files.

```sh
gh repo clone FalinGeorgiy/AdaptiveLM-Correction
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
