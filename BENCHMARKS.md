# Experiments and reproduction

[Back to the project](README.md) · [Progressive training](contexts/growth/README.md) · [Run instructions](#reproduce-the-experiments)

## Private Colab setup

Start in a trusted, full local clone with access to the private repository. Export just the history reachable from HEAD so the notebook can check out its recorded revisions. This includes committed files and commit metadata. Keep it private. The bundle excludes your working directory, Git configuration, remotes, credential store and other unmerged branches.

```sh
git bundle create ../AdaptiveLM.bundle HEAD
git bundle verify ../AdaptiveLM.bundle
```

Upload [online.ipynb](online.ipynb), [depth.ipynb](depth.ipynb) or [colab.ipynb](colab.ipynb) as a notebook to your own Colab session. Select a CUDA GPU and run the setup cell. When prompted, select the matching trusted `AdaptiveLM.bundle`. The notebook clones this file in temporary storage and downloads the public corpus independently. No GitHub token, public repository access or Drive mount is needed. A private GitHub URL alone does not grant reviewers access.

## Automatic activation at 114M and 303M

[Online notebook](online.ipynb) · [Protocol](auto_protocol.md) · [Pinned training code](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/1945ede39b098473e7fc14e7caa5f6fba33e94b1)

Use a fresh CUDA environment with PyTorch and NumPy. The first run downloads public source archives, checks SHA-256 and partitions files. Keep the three model files per size in temporary storage. The test pass reloads them once all three schedules at that size have finished. The notebook runs the pinned version and returns to the current revision for reporting.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python auto_train.py --size 114M --data data --download --out reproduction/online114
python auto_report.py reproduction/online114 --data data
python auto_report.py reproduction/online114 --csv > reproduction/online114/curve.csv
python auto_report.py reproduction/online114 --svg > reproduction/online114/comparison.svg
```

For the larger trial change the size to `303M` and use a new directory. Pass `--seed` to the trainer for replications. The report's `--data` option requires full Git history, NumPy and sources matching the recorded revision. It rebuilds the exact training order and all splits. Add `--download` for an empty cache or omit `--data` to inspect JSON records with standard Python.

The switch reads one scalar per evaluation from the signal files. Its rule is independent of test and watch metrics. Activation and a measured advantage over four are distinct events. If no trigger occurs, the run remains a four-block result even though the checkpoint contains the entire model. The acceptance criteria are in [the protocol](auto_protocol.md).

## Resume a quality run after a disconnect

For an interrupted session use [recovery.ipynb](recovery.ipynb) with the private source bundle, or run the command below twice with the same output path to pause and continue. Start a **fresh** study. The script cannot reconstruct a lost runtime from a console excerpt.

```sh
python recovery_train.py --size 303M --data data --download --out /persistent/quality303 --pause
python recovery_train.py --size 303M --data data --download --out /persistent/quality303
```

Use a dedicated persistent directory with one writer. Every 2,048 updates by default, a temporary checkpoint replaces the last complete one after writing. A model file with all AdamW tensors occupies about 3.64 GB at 303M. Allow 12 GB or more for replacement space and completed models. The notebook leaves storage permissions to the operator. A temporary runtime directory alone cannot survive loss of the machine.

A restart needs the same source files, corpus, batch order, hardware name, PyTorch and CUDA versions. It reloads AdamW, weights and the gradient scaler, verifies counters, hashes and both validation scores, then resumes at the next batch. Only completed arms are skipped. The three final tests are recorded in `quality.json`. This runner assumes no dropout or random training augmentation. It does not promise deterministic CUDA kernels. It deliberately omits speed estimates because checkpoint overhead, restarts and changing system load confound timing. Use the original uninterrupted notebook for timed comparisons.

## Long runs with identical initialization

[Depth-growth notebook](depth.ipynb). The notebook uses the recorded revisions directly. The runs require a CUDA GPU and enough memory for a full 113.85M update. The notebook uses the installed PyTorch runtime. The measured T4 used PyTorch 2.14.1+cu130. Use a separate environment for these experiments. The earlier MLX experiments remain available in [the original notebook](colab.ipynb).

### Reproduce the two schedules

Use a full Git clone and the CUDA build of PyTorch for your driver, with NumPy installed. Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` for the measured thread settings. The following commands run the current implementation in new output directories. Each pair gets the same complete starting state, byte rows and optimizer settings. The shorter model skips only identity blocks and the evaluation path always executes all 16. The 4,096-step study needs about 1 GB of extra temporary storage. It retains two files of model weights. Avoid committing those files.

```sh
python stream_bench.py --download --data data --out reproduction/stream
python stream_check.py reproduction/stream --data data
python stream_report.py reproduction/stream
python stream_report.py reproduction/stream --csv > reproduction/stream/runs.csv
python stream_report.py reproduction/stream --svg > reproduction/stream/comparison.svg

python depth_train.py --download --data data --out reproduction/depth
python stream_check.py reproduction/depth --data data --larger
python depth_report.py reproduction/depth
```

The [2,048-step protocol](stream_protocol.md) uses [7188984](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/71889840459a30a97330f64f1cfb6c65250bc0cd). The [4,096-step protocol](depth_protocol.md) uses [e11984a](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/e11984a83223c2246545bd6a112d0ba251ed5888). The check scripts compare the source hashes declared by each experiment to its pinned revision. For exact provenance, run each trainer at its pinned revision and return to the current revision for reporting, as the notebook does. Add `--history` to the stream checks only for results from their pinned revisions in a full Git clone. On the earlier MLX environment, `python stream_reference.py --download --data data` produces the optional fixed eight-byte table control. It does not participate in training.

For the optional diagnostic in [1e35ee1](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/1e35ee169d4302116bdcc4748fc43b213c1a4213), set both RUN_LARGER and RUN_FOUR in the notebook. In a local clone, run `python depth_train.py --data data --arm four --out reproduction/depth/four` after the longer pair and rerun its check and report. This control keeps 12 blocks neutral throughout training. Only four blocks, the embeddings, the head and the final normalization train. The saved file still contains all 16 blocks. Its fixed last position and single seed limit the interpretation of elapsed time.

### Branch from a shared optimizer state

Enable RUN_FORK in the Colab notebook to repeat the [transition check](contexts/fork/README.md) independently of the other runs. This uses one shared prefix and three validation-only continuations. A full Git clone can also run the [pinned code](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/5701b77191a8d61e9ea31de97f244e01e720576b) and check it with the current report script.

```sh
python depth_fork.py --data data --download --out reproduction/fork
python fork_report.py reproduction/fork --data data
```

The optional `--data` check in the report requires NumPy and Git history to verify the batch sequence, validation data and pinned source files. For the archived results, use `python fork_report.py contexts/fork --data data --download`.

### Train on local files

```sh
python depth_train.py --arm grow --seed 1234 \
  --train corpus/train/*.c corpus/train/*.cc \
  --valid corpus/validation/*.cc \
  --test corpus/test/*.cc --out reproduction/my-model
```

Replace the example paths with distinct files. Rows are deduplicated in training, validation and test order. Training uses one permutation of non-overlapping 129-byte rows, rounded down to batches of eight. At least 1,032 training rows are required. The growth run activates all blocks after three quarters of its updates. Use `--arm both` in a fresh directory for a local single-pair check. Select targets and settings before scoring the test files. The published protocol reports require the public data and fixed seeds.

The output includes `grow.pt` or `full.pt` with the full model state, configuration fingerprints and metrics in separate JSON files. The script checks the saved weights, restores them into a new network and rescores validation before test. It keeps all data and weights local. The state dict is suitable for inference and further fine-tuning. Exact optimizer resumption would require additional state.

```python
import json
from pathlib import Path
from depth_train import restore

folder = Path("reproduction/my-model")
log = json.loads((folder / "runs/1234-grow.json").read_text())
model = restore(folder / "grow.pt", log["final"]).eval()
```

## Three-epoch experiments

Enable RUN_HORIZON, RUN_EXTENDED or RUN_RECIPES in [Colab](colab.ipynb) to run each study at its measured revision. The following commands run the corresponding schedules from the current checkout. Use a fresh output directory. Reports require only standard Python. Training requires the MLX environment described in the [project guide](README.md).

```sh
python horizon_bench.py --require-cuda --data data --download --out reproduction/long/screen
python horizon_bench.py --require-cuda --data data --download --screen reproduction/long/screen --out reproduction/long/confirm
python horizon_report.py reproduction/long
python horizon_bench.py --require-cuda --data data --download --extended --out reproduction/long/extended
python horizon_report.py reproduction/long --extended
python horizon_bench.py --require-cuda --data data --download --recipes --out reproduction/long/recipes
python horizon_report.py reproduction/long --recipes
```

Append `--svg` to a report command to emit the chart. The D screen must precede D confirmation. E and F run independently. These scripts retain JSON metrics and hashes. Use `local.py train` with `--mode extended-late` to save a model on your own files.

| Study | Fixed comparison | Measured source |
|---|---|---|
| [D](contexts/horizon/README.md) | Matched four-byte priors with validation-only selection | [a83aad0](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/a83aad0cf3336fb4b6c51439bd837c7a617684ea) |
| [E](contexts/horizon/extended.md) | Matched eight-byte priors and a compact control | [e4019df](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/e4019dfaf7ea1eae9b244ac48f927516a3f3acd7) |
| [F](contexts/horizon/recipes.md) | Change both the initialization and training schedule with a common output scale | [5aa52dd](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/5aa52dd8c5803c410907fe8bf54351a84e677924) |

All three studies reuse the same training and validation windows. Final test files differ. Each run builds its initialization solely from training bytes. Validation informed the experiment designs. Compare arms within a study. The earlier [audit](audit/README.md) covers the original experiments and predates these runs.

## Progressive training

A full-width run executes all eight updates on 16 blocks of width 768. A growth run executes seven updates on six blocks of width 128, maps the learned weights into the larger network and takes the last update at full width. Both schedules start from three-byte statistics gathered on the training rows. Both finish with the same checkpoint schema. The [growth protocol](growth_protocol.md) records the ordering, timing boundary, strict comparisons and references.

A and B use different files from Lua and fmt. C trains and evaluates on new projects, zlib and GoogleTest, using one file per language per partition. Every split trains from scratch. The fresh projects test whether the recipe transfers to different files and distributions. The trained weights are not carried between projects.

To reproduce the measurement, budget about 11 GB of temporary space for 24 full-size safetensors checkpoints. The runner reloads each one and checks the test results. Validation, automatic rate estimation, growth and the logit check are timed. Reading the corpus, testing, saving, reloading and hashing the final checkpoints are outside the measurement. Wall time to run the entire suite can therefore be much longer than the sum of the fit times.

The [research audit](audit/README.md) reports a follow-up against calibrated full width. The measured [replication code](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/7a68462ba63489d64e3f9827db3ca69cfcd83a8d) generated [30 runs](contexts/replication/runs/). Separate [first-step diagnostics](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/52633b52294dc1019e5f65d73b4277e9cb2a3f40) evaluate restored parameter groups on validation only. Use fresh output directories for each command.

~~~sh
python replication.py --data data --download --out reproduction/replication --require-cuda
python first_step.py --data data --out reproduction/first_step --require-cuda
python sample_size.py --data data > reproduction/sample_size.csv
python research.py --check
~~~

## Compact initialization

| GPU | Split | Previous → new steps | Median paired speedup | Test bits per byte ↓ | Next-byte accuracy ↑ |
|---|---|---:|---:|---:|---:|
| [Tesla T4](contexts/t4/README.md) | A | 32 → 8 | **2.87×** | 3.2741 → 3.0302 | 46.54% → 51.25% |
| Tesla T4 | B | 32 → 8 | **2.57×** | 3.4388 → 3.1518 | 42.75% → 47.94% |
| [Apple M1](contexts/m1/README.md) | A | 32 → 8 | **3.65×** | 3.2752 → 3.0302 | 46.59% → 51.25% |
| Apple M1 | B | 32 → 8 | **4.01×** | 3.4365 → 3.1518 | 42.66% → 47.94% |

Each row uses four seeds. We divide the previous recipe's full time by the new recipe's full time within each seed, then take the median. Quality scores are means. A win also requires final validation loss at or below the best reference epoch. See the [study plan](context_protocol.md), [implementation](context_init.py) and [raw records](contexts/).

**How much did training add?** On the T4, direct weight construction with zero optimizer updates took 0.125 s on A and 0.130 s on B, including validation. It reached 50.87% and 47.97% accuracy. The uncompressed table alone reached 51.29% and 48.30% and had the lowest test loss on both splits. For short-context prediction on these files, that table is a strong baseline. The network is useful when further gradient training or a standard checkpoint matters.

## AdamW and Muon at matched budgets

[The four-way comparison](contexts/optimizers/README.md) holds architecture, batches and step count fixed. Each run updates all 113.85M parameters for one epoch on the same T4. Muon handles the 96 hidden matrices, with AdamW on the remaining parameters. The [study plan](optimizer_protocol.md) fixes learning rates across starts within each optimizer.

![Comparison of four initialization and optimizer combinations](contexts/optimizers/comparison.svg)

**At these rates, AdaptiveLM + Muon had the highest mean test accuracy and lowest mean test loss on both splits.** It took about 1.5 times as long as AdaptiveLM + AdamW. On B its mean test loss advantage over random + Muon was only 0.0413 BPB, and its validation loss was worse. Accuracy alone hides that difference.

The adaptive AdamW arm deteriorated sharply at the common peak rate of 0.0003. The [earlier pilot](contexts/wide/README.md) at 0.000002 scored better than all four arms using different seeds. This sensitivity makes tuning essential before choosing an optimizer. The repository keeps its original defaults.

## Scaling and transfer

- **[113.85M parameters, trained from scratch](contexts/wide/README.md).** The 16-block network took 11.19 s on A and 11.45 s on B after statistical initialization. Time ratios against the random baseline's first near-best validation epoch were 9.14× and 9.08×. At eight updates the random start was faster per run. It took more epochs to reach its own target. This [pilot](wide_protocol.md) used only one pair per split and different learning rates.
- **[Qwen2.5-Coder-1.5B, frozen weights](contexts/transfer.md).** An external token table improved next-token accuracy from 52.84% to 53.64% on A and from 47.64% to 48.05% on B. This [separate experiment](pretrained_protocol.md) measures inference quality. It uses a different tokenizer, requires a table at inference and provides no evidence of faster pretraining.

**Scope of the studies above.** Both small splits contain Lua and fmt source code, with 32,768 training targets per epoch. They were used during development. Seeds vary initialization and order on the same files. No trial evaluates functional code correctness, long-context reasoning or the cost of training a production LLM. No training step uses a teacher model or synthetic teacher labels.

## How the three-byte initialization works

1. **Estimate conditional probabilities.** Keep 87 frequent input bytes and one shared class for the rest. Preserve all 256 output bytes. Smooth each conditional distribution with its shorter suffix. Counts never cross window boundaries.
2. **Spend limited capacity on useful contexts.** Estimate how much better a context predicts its next byte than its shorter suffix. Remove one matching occurrence from the longer context while keeping the parent estimate fixed. Rank by summed log-probability gain.
3. **Encode the selected contexts.** Attention heads read the previous two positions. Markers suppress missing history at row starts. Across six feed-forward blocks, 88 units select single classes, 936 select pairs and 2,048 select triples. Each longer context adds the difference from its shorter representation.
4. **Build the output weights.** Project the centered log probabilities onto 87 directions. A final unused direction equalizes hidden-state norms for LayerNorm. The [standard forward pass](model.py) and checkpoint schema stay unchanged.

## Related work

[Net2Net](https://arxiv.org/abs/1511.05641) describes widening and deepening networks while preserving their function. [bert2BERT](https://arxiv.org/abs/2110.07143) studies reusing smaller language models. [LiGO](https://arxiv.org/abs/2303.00980) learns a mapping between Transformer sizes. Here the transfer is deterministic. The experiment combines a count-based starting point, an explicit map for a trained pre-norm decoder and a training-only rate probe. We make no priority claim for network growth.

## Reproduce the experiments

After preparing the environment and data, run each benchmark in a fresh directory. Add `--require-cuda` to enforce NVIDIA execution. Each study records its environment, data fingerprints, source hashes and timing logs.

```sh
python -m unittest discover -v
python growth_bench.py --data data --download --out reproduction/growth
python growth_report.py reproduction/growth
python growth_report.py reproduction/growth --svg > reproduction/growth/comparison.svg
python context_bench.py --data data --out reproduction/compact
python context_report.py reproduction/compact
python wide_bench.py --data data --out reproduction/wide
python context_report.py reproduction/wide --wide
python optimizer_bench.py --data data --out reproduction/optimizers
python optimizer_report.py reproduction/optimizers
```

Each command uses the current checkout. The [Colab notebook](colab.ipynb) checks out the measured revisions for the numerical runs and returns to the current revision for analysis. To repeat a study from the command line, use the corresponding source revision for training. Run the reporting command from the current revision.

| Study | Measured source | Protocol | Report |
|---|---|---|---|
| Progressive growth | [2df92b6](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/2df92b61e0df57f34e61784a6ee7e63d4f5a393f) | [Growth](growth_protocol.md) | [T4](contexts/growth/README.md) |
| Optimizers | [d5fd338](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/d5fd338d045faac99a9c31b053bef854a9f129d1) | [Fixed budget](optimizer_protocol.md) | [T4](contexts/optimizers/README.md) |
| Frozen transfer | [421aac6](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/421aac68e22d37a8bb5a32b9bea1caa797f2f446) | [Transfer](pretrained_protocol.md) | [T4](contexts/transfer.md) |
| Wide pilot | [d9b1014](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/d9b10140b81018be49a3eb9aa575449ec3da7e2b) | [Scaling](wide_protocol.md) | [T4](contexts/wide/README.md) |
| Compact | [6ff7733](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/6ff77334c8ebce2dfb87a2538b13856b83fdf7b8) | [Initialization](context_protocol.md) | [T4](contexts/t4/README.md) / [M1](contexts/m1/README.md) |

The T4 runs used a Colab GPU. The M1 ran on battery during interactive browser use. Load varied, and absolute wall times should be interpreted accordingly. We retained all measured trials.

For the optional frozen check, run `python pretrained.py --data data --out reproduction/transfer.json` in a separate CUDA PyTorch environment with Transformers. The [recorded versions](contexts/transfer.json) include PyTorch 2.14.1+cu130 and Transformers 5.24.1. Only the public safetensors checkpoint and tokenizer files are required.

## Earlier experiments

- [Two-byte count initialization](counts/README.md) compared a four-epoch start with ordinary training. The [protocol](count_protocol.md) and reverse-order controls are preserved.
- [Cached activations and approximate gradients](EXPERIMENTS.md) reduced gradient error but missed the consistent time-to-quality criterion.
- [Balanced batch sampling](sampling/README.md) helped on one split and slowed the other.
- [Contributing](CONTRIBUTING.md) explains how to check changes and report another workload.

The code uses the [MIT License](LICENSE). Lua, fmt, zlib, GoogleTest and the optional pretrained model are obtained separately and retain their upstream licenses.

## Verify the individual fits

The [run ledger](contexts/horizon/runs.csv) gives one row per fit on D, E or F, including the validation screen and checkpoint check. Accuracy is a fraction. Blank test scores mean that only validation was evaluated. A blank hit time with a target means the fitted network never met the threshold at full size on the recorded grid. Per-stage optimizer rates, training losses and validation curves are in the linked JSON records.

Run `python verify_horizon_data.py --data data --download --history` from a full clone with the training dependencies installed. This rebuilds source windows and all ordered three-epoch input streams on the CPU, checks for reused test windows and compares source fingerprints with the original Git revisions. Omit `--history` in a release ZIP. The [standard report check](verify_reports.py) rebuilds the ledger and figures offline without MLX or the original data.

## Checkpoint round trip

[See the measured fit, save and reload times](contexts/horizon/checkpoint.md). Run `python checkpoint_check.py --require-cuda --download --data data --out reproduction/checkpoint` to test the public training and evaluation commands in fresh processes. This requires about 1 GB of temporary space for two float32 checkpoints. The script reuses D training and validation windows and the matched eight-byte schedules. It runs late first and wide second on seed 519257. Each pair uses a common extra shuffle in the local CLI. The training subprocess timer includes reading files, training, computing the final digest, saving weights and exiting. The complete timer also includes starting another process to verify the weight digest and score the same validation file. The temporary checkpoints are removed automatically. Keep the two JSON logs and manifest for inspection.

This check has a single fixed order and no independent test evaluation. Use it to validate serialization and show the overhead outside the fit timer. Its elapsed times do not enter the four-seed estimates.

## Small-model development experiments

Use a BF16-capable CUDA system, PyTorch 2.6.0 with CUDA 12.4 and NumPy 2.2.2 for the recorded setup. Each job builds the same byte windows from public, hash-pinned archives. Public downloads include ten archives because earlier evaluation exclusions include two transfer projects. No credentials or private corpus are required. The model uses eight projects. Keep artifacts and source archives out of version control.

```sh
mkdir -p reproduction
python -Bu small_train.py --data data/small --download --out reproduction/base > reproduction/base.log
python -Bu small_train.py --middle --data data/small --download --out reproduction/middle > reproduction/middle.log
python -Bu small_forks.py --data data/small --download > reproduction/forks.log
python -Bu small_train.py --growth --data data/small --download --out reproduction/growth > reproduction/growth.log
```

[Initial pair](small_protocol.md) · [Supplementary controls](small_middle.md) · [Fork diagnostic](small_forks.md) · [Growth horizon](small_horizon.md). The first timer for each fit excludes shared data setup and the discarded warm-up. Provider runtime includes that work. The probe runner has its own diagnostic timer. The fixed-depth and growth scripts verify the checkpoint locally in the job. Raw weights are not exported by the remote experiment.

For offline reproduction, use the standard-library commands below on the archived logs. The reports require complete, matched runs.

```sh
python small_report.py contexts/small/run.log
python small_frontier.py contexts/small
python small_frontier.py contexts/small --csv
python small_fork_report.py contexts/small
python small_horizon_report.py contexts/small
python small_budget.py contexts/small/run.log
```

Two follow-ups use the same data and targets. [Age-based warm-up](small_local.md) varies training, while [CUDA graph replay](small_graph.md) compares execution with no change in active depth. Run separately and preserve both logs.

```sh
python -Bu small_train.py --local-rates --data data/small --download --out reproduction/rates > reproduction/rates.log
python -Bu small_train.py --graphs --data data/small --download --out reproduction/graphs > reproduction/graphs.log
```

Rebuild the paired reports with `python small_compare.py contexts/small` and `python small_compare.py contexts/small --graphs`. The latter checks all 24 recorded segment losses and development measurements plus SHA-256 fingerprints of model weights. The graph runner is specific to the fixed shapes, optimizer and twelve active layers in this study. Reusing the graph after a depth change requires a new capture.
