# FLM · Selective Layer Training for Language Models

[![Verify](https://github.com/FalinGeorgiy/FLM/actions/workflows/verify.yml/badge.svg)](https://github.com/FalinGeorgiy/FLM/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/license-MIT-18745e)](LICENSE)

**Can we reach the same model quality in fewer GPU-hours?** FLM studies how often each Transformer layer needs to train. We use gradient statistics from AdamW to choose which layers to update, then evaluate the full model.

Our first target is a **3× speedup on the same tokens** with a drop of **at most 2 percentage points in next-token accuracy** relative to training every layer on every step. A useful schedule also has to beat the fastest smaller model that meets the same accuracy requirement. We train on C and C++ source code and publish the protocols, raw logs and unsuccessful runs.

**The 3× target remains open.** On 100.66 million tokens, selecting layers by gradient gave a **3.87×** speedup over training all 24 layers, but accuracy fell by 5.75 to 6.32 points. A fixed eight-layer model was the fastest configuration to stay within the limit on all three seeds, at **2.64×**.

[Results by seed](contexts/tall/README.md) · [Verify the results](#verify-the-results) · [1B experiments](#gradient-guided-updates-at-297m-and-1b) · [GPU costs](contexts/tall/hardware.md) · [Contribute](CONTRIBUTING.md)

## Which layers need an update?

We start with a 24-layer, 32.22M-parameter Transformer. Every 256 steps we train all layers for 16 steps. The [controller](gradient_plan.py) uses the [changes in AdamW moments](gradient_protocol.md#controller) during those steps to rank layers by how consistently their gradients point in the same direction. It then trains the first layer and the highest-ranked remaining layer. A simpler schedule uses the first two layers instead. Both schedules finish with 128 full updates and export all 24 layers. The fixed-depth runs train and export only the layers they use.

| Training method | Pass time | Speedup | Accuracy | BPB ↓ | Worst drop | Within 2 pp |
|---|---:|---:|---:|---:|---:|---:|
| All 24 layers | 393.92 s | 1.00× | 73.84% | 1.0649 | — | 3/3 |
| Gradient selection | 101.97 s | 3.87× | 67.57% | 1.3473 | 6.32 pp | 0/3 |
| First two layers between full updates | 101.00 s | 3.95× | 69.11% | 1.2859 | 4.86 pp | 0/3 |
| **Fixed 8 layers** | **149.31 s** | **2.64×** | **72.43%** | **1.1298** | **1.53 pp** | **3/3** |
| Fixed 6 layers | 118.38 s | 3.33× | 71.99% | 1.1525 | 2.013 pp | 2/3 |

Each of the [30 runs](contexts/tall/README.md) processed 100,663,296 tokens in 12,288 updates on an RTX 6000 Ada. Within each seed, all methods shared the initial weights before trimming and the same batch order. Times include validation and eight checkpoint saves, reloads and checks. We report medians across three seeds, computing each speedup within its pair. The worst drop is the largest loss in development accuracy relative to full depth, in percentage points (pp).

Six layers came closest to the milestone, missing the limit by 0.013 points on one seed. The simple schedule took about as long as the controller and achieved higher accuracy on every seed. We have yet to show that selecting layers by gradient improves on either alternative.

### How soon did each model reach the same early target?

We timed the first verified checkpoint with at least 55% accuracy and at most 1.65 bits per byte (BPB). Median times were 9.28 s for three fixed layers, 24.97 s for the controller and 49.53 s for all 24 layers. This is an early checkpoint. Full pretraining speed at matched quality remains an open question.

[Protocol](tall_protocol.md) · [Learning curves](contexts/tall/long.svg) · [Raw measurements](contexts/tall/long.csv) · [Accuracy thresholds](contexts/tall/tolerance.md) · [Layer choices](contexts/tall/efficiency.md) · [Effect of depth](contexts/tall/depth.md)

## Verify the results

Use Python 3.10 or later. This checks file hashes and rebuilds the published reports from the recorded logs using only the standard library. It requires no GPU or training data downloads.

```sh
git clone https://github.com/FalinGeorgiy/FLM.git
cd FLM
python3 verify_reports.py
```

[Run the GPU experiments](#run-the-gpu-experiments) · [Colab setup](BENCHMARKS.md#private-colab-setup) · [Training on your own files](BENCHMARKS.md#train-on-local-files) · [Research audit](audit/README.md)

## Gradient-guided updates at 297M and 1B

We used AdamW gradient statistics to select a second active block alongside block one. The complete model trains for 16 steps out of every 256 and the last 128 steps. We also measured an equally sparse schedule that always uses the first two blocks. Fixed models were trimmed before training and exported at their own depth.

| Model | Updates | Full depth | Gradient policy | Fixed sparse schedule | Compact 1 block | Full / gradient | Worst accuracy loss vs best fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| [297M](contexts/gradient/code.md) | 3,072 | 217.64 s | 76.46 s | 76.40 s | 24.96 s | 2.85× | 1.65 pp |
| [1.024B](contexts/gradient/billion.md) | 2,048 | 461.77 s | 149.27 s | 146.71 s | 30.03 s | 3.10× | 1.80 pp |

The gradient policy satisfied the accuracy allowance on every paired seed at these sizes. **On all six pairs the compact one-block control finished sooner, had higher accuracy and reached the joint target earlier.** The 1B policy used all 20 blocks on 256 updates and two blocks otherwise. Only about 1.31 million real tokens were predicted per arm at 1B. These early results leave full pretraining speed unresolved.

Times and within-seed ratios are medians over three seeds. Every arm includes two verified checkpoint exports. The joint target was 2.55 BPB and 38% next-token accuracy. The smaller [byte pilot](contexts/gradient/pilot.md) missed the two-point allowance. [Cost decomposition](contexts/gradient/cost.md) · [Registered design](gradient_protocol.md) · [100M-token follow-up](contexts/tall/README.md)

## Run the GPU experiments

<details>
<summary>Commands for the 100M-token study, selective training, MoE and growth experiments</summary>

For GPU runs, the recorded environment used PyTorch 2.6.0 with CUDA 12.4, NumPy 2.2.2 and BF16 autocast. The commands below download public source archives and train models. Run each in a fresh directory so generated checkpoints stay separate.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p reproduction
# Run each selective comparison in a fresh directory
export CUBLAS_WORKSPACE_CONFIG=:4096:8
(mkdir reproduction/byte && cd reproduction/byte && python3 -Bu -m selective_train small 171137 > run.log)
(mkdir reproduction/code && cd reproduction/code && python3 -Bu -m selective_train tokens 171137 > run.log)
(mkdir reproduction/experts && cd reproduction/experts && python3 -Bu -m moe_train > run.log)
# One 100.66M-token paired seed on RTX 6000 Ada
(mkdir reproduction/tall && cd reproduction/tall && python3 -Bu -m tall_train 137873 > run.log)
unset CUBLAS_WORKSPACE_CONFIG
# Six depth schedules on one paired seed at 1.4M
(mkdir reproduction/prefix-118043 && cd reproduction/prefix-118043 && python3 -Bu -m prefix_train 118043 > run.log)
# Short comparisons at 1.4M, 114M and 303M
(mkdir reproduction/compact && cd reproduction/compact && python3 -Bu -m replay_scale compact > run.log)
# Separate 1B comparison
(mkdir reproduction/large && cd reproduction/large && python3 -Bu -m replay_scale large > run.log)
```

[Other seeds and depth schedules](replay_depth.md) · [Train on local files](BENCHMARKS.md#train-on-local-files) · [All benchmarks](BENCHMARKS.md) · [Contributing](CONTRIBUTING.md)

</details>

## More experiments

[Small mixture of experts](contexts/selective/mixture.md) · [Selective updates](contexts/selective/README.md) · [Model growth](contexts/replay/scale.md) · [CUDA Graphs](contexts/replay/README.md) · [All benchmarks](BENCHMARKS.md)

<details>
<summary>RTX A6000 results from 1.4M to 1B parameters</summary>

## Selective updates on RTX A6000

Every eighth update uses all twelve blocks. The other seven use four. This averages five blocks per training update. The selective model is evaluated at twelve. Each fixed model uses the same prefix at training and evaluation. Both keep twelve blocks resident. CUDA Graphs, a shared AdamW schedule and deterministic algorithms apply to both sides.

| Study | Fixed 4 | Fixed 5 | Fixed 6 | Fixed 10 | Fixed 12 | Every eighth | Within 2 pp for every eighth |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.4M byte | 25.39 s | 30.10 s | 34.31 s | 54.05 s | 64.41 s | 31.38 s | 1/4 |
| 297M token | 38.57 s | 45.40 s | 50.26 s | 72.48 s | 83.41 s | 46.82 s | 4/4 |

Times are medians through verified reload. The allowance is two absolute percentage points below each seed's best fixed development accuracy. BPB is reported separately. Both studies use four matched seeds with reversed run orders. The 297M diagnostic uses about 0.66M predicted tokens per run. It cannot establish the time needed to train an LLM to the same quality.

[All endpoints, curves and costs](contexts/selective/README.md) · [Matched block counts](contexts/selective/cost.md) · [Shared and routed experts](contexts/selective/mixture.md) · [Frozen protocol](selective_protocol.md)

## RTX A6000 benchmarks

The two comparisons below answer different questions. **Depth growth** changes how many blocks train at each step. **CUDA Graphs** replay the same training operations with less launch overhead. We measure the effects separately.

### What changes when the model grows?

Both runs used CUDA Graphs, identical starting weights and the same 196,608 C/C++ byte predictions. The upper blocks started as identity functions. Full depth trained every block from the start. Growth trained four blocks for 96 updates and all blocks for the next 96.

| Model | Active blocks | Full time | Growth time | Full / growth | Δ BPB ↓ | Δ accuracy (pp) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 1.4M | 4 → 12 | 1.199 s | 1.137 s | 1.055× | +0.006263 | +0.049 |
| 114M | 4 → 16 | 10.444 s | 8.695 s | 1.201× | −0.019085 | +0.403 |
| 303M | 4 → 24 | 25.475 s | 20.265 s | 1.257× | −0.006574 | +1.404 |
| 1B | 4 → 20 | 93.317 s | 64.799 s | 1.440× | +0.002460 | −0.635 |

Deltas are growth minus full depth at step 192 on the development split. Lower bits per byte (BPB) and higher next-byte accuracy are better. The timer includes model transfer, graph capture, updates, validation, checkpoint writing, reload and rescoring. It excludes shared setup, downloads, CPU model construction and disposable warm-up.

At **1B**, updates alone took 36.27 s at full depth and 22.21 s with growth. Peak PyTorch allocation before export was **16.98 GiB in both runs**. Both retained all weights. The 114M and 303M scores improved on this short run. Each size used one seed, full depth ran first, and no fixed shallow control ran at this budget. These results apply to the first 192 updates. Longer runs are needed to measure time to convergence.

[Protocol](replay_scale.md) · [Time, memory and estimated FLOPs](contexts/replay/scale.md) · [Raw 1B log](contexts/replay/scale-large.log) · [Other sizes](contexts/replay/scale-compact.log)

<details>
<summary>View the learning curves by elapsed time and estimated training FLOPs</summary>

![Development BPB on the same C/C++ stream at four model sizes](contexts/replay/scale.svg)

</details>

### How much time does CUDA graph replay save at full depth?

All twelve blocks of the 1.4M model trained for 6,144 updates on 50,331,648 byte predictions. Each pair used the same GPU allocation, initial weights and batch order. The target required **BPB ≤ 1.65 and accuracy ≥ 69% at the same check**, followed by a verified checkpoint reload.

| Seed | Eager pass | Graph pass | Eager to target | Graph to target | Speedup to target |
|---|---:|---:|---:|---:|---:|
| 782903 | 238.19 s | 57.57 s | Miss | Miss | — |
| 468701 | 130.25 s | 56.20 s | 124.37 s | 53.75 s | 2.314× |
| 953021 | 130.86 s | 56.43 s | 118.97 s | 51.64 s | 2.304× |

Final weight hashes matched within all three pairs. All 72 recorded loss segments and development checks matched. Eager timing varied considerably. In the separate 192-step study, graph replay had little effect on full-depth update time at 303M and 1B. The small-model gain should not be extrapolated to larger workloads.

[Paired results and uncertainty](contexts/replay/README.md) · [Execution protocol](replay_protocol.md) · [Original single-seed pilot](contexts/small/graphs.md)

## Earlier growth study with eight initial blocks

We compared five fixed depths with one switch from eight to twelve blocks after update 2,048. Each of four new seeds covered all six schedules on the same GPU with CUDA Graphs, matching initial weights and 6,144 batches. The eight-block and growing models had identical weight hashes at the switch.

**Only fixed twelve reached the joint target, on three of four seeds.** Fixed ten finished sooner and had lower final BPB than growth on all four. The table shows final development scores and times through verified reload. The last column compares each schedule with the most accurate fixed depth for each seed.

| Active blocks | Median verified pass s | Median final BPB | Median final accuracy | Worst loss vs best fixed accuracy (pp) |
|---|---:|---:|---:|---:|
| 4 | 22.48 | 1.7492 | 66.675% | 2.484 |
| 6 | 30.69 | 1.7001 | 67.688% | 1.413 |
| 8 | 39.84 | 1.6626 | 68.315% | 0.775 |
| 10 | 47.55 | 1.6472 | 68.681% | 0.696 |
| 12 | 56.88 | 1.6267 | 68.968% | 0.079 |
| 8 → 12 | 51.55 | 1.6579 | 68.411% | 0.739 |

The [two-point allowance](contexts/prefix/tolerance.md) was exploratory. This earlier grid did not include five blocks. When we allowed accuracy to fall up to two percentage points below the best fixed model and set no BPB limit, **six blocks** were fastest on every seed. The median paired pass speedup over twelve was **1.865×**. The six-block model missed the original BPB limit every time. Keeping BPB ≤ 1.65 and lowering the accuracy floor to 67% gave four hits for twelve, three for ten and none for growth.

All variants kept twelve blocks in memory and used a shared training recipe. Independent tuning and evaluation on new projects remain open. The final test set stayed sealed.

[Prespecified protocol](prefix_protocol.md) · [Per-seed results and clock curves](contexts/prefix/README.md) · [Measurements (CSV)](contexts/prefix/prefix.csv)

## Repeatability at 303M

In [twelve controlled runs](contexts/prefix/attention.md), two eager repeats diverged on the first update with default attention. CUDA graph capture began at update nine. The isolated attention test produced equal forward outputs and different gradients at head dimensions 256 and 512. Forcing math attention or enabling deterministic algorithms with the specified cuBLAS setting restored exact agreement within each condition at 303M. The full 1B model has yet to undergo this diagnostic.

[Reproduction instructions](replay_followup.md) · [Attention audit log](contexts/prefix/audit303.log)

</details>

<details>
<summary>Ten depth schedules and 50.33 million byte predictions</summary>

## Ten depth policies with CUDA Graphs

**Only full depth reached the joint development target**, on two of three fresh seeds. Across [30 matched runs](contexts/replay/depth.md), automatic growth reduced median pass time from 58.17 to 37.61 seconds but lost an average 2.18 accuracy points in paired comparisons. The lookahead controller kept four blocks at all nine decisions. Its final hashes matched fixed four on all seeds, with extra probing cost.

Full depth led four at equal steps from step 768 through the end on each seed. At the end of their shared clock window, four still led on both metrics. These independent curves do not identify a profitable switch. [Paired uncertainty and equal-work comparisons](contexts/replay/depth.md#when-does-full-depth-lead) · [Controller protocol](replay_depth.md)

![Ten depth schedules and verified outcomes](contexts/replay/depth.svg)

## Small models, 50.33 million byte predictions

**Neither [growth schedule](contexts/small/growth.md) reached the joint target.** Staged growth finished a pass in 154.26 seconds at 1.722847 BPB. Late growth took 109.28 seconds at 1.733346 BPB. Full depth took 242.59 seconds at 1.609052 BPB. These shorter pass times do not establish a speedup at matched quality.

[Warming newly enabled blocks independently](contexts/small/local.md) improved staged BPB slightly but missed the target. An earlier switch after 512 updates also missed, reaching 1.688988 BPB and 67.938% accuracy.

The [four fixed depths](contexts/small/depths.md) share starting weights and the same C/C++ stream. Only 12 blocks met the joint development target of 1.65 BPB and 69% accuracy. The verified checkpoint took 210.12 seconds. Four blocks led at the end of the common clock window. These are prefixes at one width, with no independent per-depth tuning yet.

[Paired probes](contexts/small/forks.md) compared staying with activating the next blocks at three common states. All short and longer decisions favored staying. An always-stay rule would have matched them. The diagnostic took 62.06 seconds in probes alone. No test scores were used. See the [design](small_protocol.md), [timing calculation](contexts/small/budget.md) and [replication plan](small_search.md).

</details>

<details>
<summary>Delayed activation at 114M and 303M, including the 8,192-step study</summary>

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

</details>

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
gh repo clone FalinGeorgiy/FLM
cd FLM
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
