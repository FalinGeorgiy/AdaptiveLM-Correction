# Earlier experiments with cached states and smaller batches

[Back to the current experiment](README.md)

Can a Transformer train faster by reusing activations from earlier updates? This experiment trains all six blocks of a small causal language model from scratch on C and C++ source code. It uses no distillation or teacher outputs.

**The correction reduced median relative gradient error by 42.1% compared with the original cache. It did not consistently reduce time to the same validation quality.** With the correction enabled after three full epochs, the model reached the target in 3 of 6 runs and beat full training in 2. In a separate experiment, delaying the cache until after six full epochs improved target attainment to 6 of 6, with only 1 win on time. The CLI defaults to full training.

Download [report.html](report.html) and open it locally to explore the results offline. Switch between the two data splits, compare gradients across layers, and inspect the time and epoch at which each run reached its target.

## Smaller batches without cached activations

A [separate study with 18 runs](sampling/README.md) compares full batches with two ways of choosing 24 of 32 windows after epoch 3. Both uniform sampling and [balancing the byte distribution](selection.md) reached the validation target for all six seeds. Both were faster than full training on all three seeds of split B and slower on all three seeds of split A.

For the balanced method, the median **within-pair** time change was +6.7% on A and −13.2% on B. The chart divides each time by the full run for that same seed. These percentages can differ from comparing the two group medians. Balanced sampling reached the target sooner than uniform sampling in 3 of 6 pairs. It reduced raw gradient error on 4 of 6 diagnostic batches. We found no consistent timing advantage over simple random selection.

![Paired time and training bytes needed to reach the validation target](sampling/cost.svg)

## Main experiment

We trained five variants with six random seeds for 30 runs. Each split uses three seeds. Time is the median duration of the entire run in seconds. Bits per byte (BPB) measures the mean test loss of the final checkpoints. Lower is better. Hits count runs that reached their validation target.

| Method | A time (s) | A test BPB | A hits | B time (s) | B test BPB | B hits |
|---|---:|---:|---:|---:|---:|---:|
| Full training, 12 epochs | 9.79 | 3.8602 | 3/3 | 10.53 | 3.9381 | 3/3 |
| Full training, 10 epochs | 8.08 | 3.8995 | 0/3 | 8.49 | 3.9660 | 2/3 |
| Original cache | 7.86 | 3.8874 | 1/3 | 8.34 | 3.9430 | 3/3 |
| Correction without weight history | 8.16 | 3.8983 | 0/3 | 8.82 | 3.9412 | 3/3 |
| Correction with weight history | 7.51 | 3.8980 | 0/3 | 8.43 | 3.9403 | 3/3 |

For each seed the target is the best validation BPB of the 12-epoch full baseline plus 0.03. We check at the end of each epoch. A practical speedup requires a hit in every run, a lower median time to target on each split, and an increase in mean test loss of at most 0.03 BPB per split. We leave missed targets unfilled. The [protocol](protocol.md) set these rules before the main experiment. We did not select checkpoints or tune parameters on the test results.

On split A, correction with weight history saved 23.3% of the median time for 12 epochs and increased mean test loss by 0.0378 BPB. On B, it saved 20.0% and increased mean test loss by 0.0022 BPB. Median time to target on B was 6.43 seconds with correction and 6.95 seconds with full training. The full baseline reached its target at epoch 8 in all three pairs. The corrected runs needed 8, 9 and 10 epochs. Extra updates consumed some of the per-step savings.

## Delaying the cache

After the main experiment, we ran [a follow-up](followup.md) on the same files using six new seeds. Each seed had three 12-epoch runs. The early and delayed variants both used the correction with weight history. They differed only in when they began caching and reusing states.

Times are medians over three runs. A dash means at least one run missed the target, so we omit the median time to target. The last column compares mean test BPB with full training.

| Split | Method | Hits | Time to target (s) | Total time (s) | Change in test BPB |
|---|---|---:|---:|---:|---:|
| A | Full training | 3/3 | 16.33 | 21.54 | 0.0000 |
| A | Cache from epoch 4 | 1/3 | — | 18.30 | 0.0257 |
| A | Cache from epoch 7 | 3/3 | 18.09 | 19.77 | 0.0054 |
| B | Full training | 3/3 | 14.35 | 28.06 | 0.0000 |
| B | Cache from epoch 4 | 3/3 | 11.63 | 19.56 | -0.0018 |
| B | Cache from epoch 7 | 3/3 | 11.80 | 19.91 | -0.0089 |

On A, delaying the cache raised the number of hits from one to three. Every delayed run reached the target at epoch 11, while full training needed 10, 9 and 9 epochs and won all three timing comparisons. Across both splits, delaying the cache beat full training on time to target in one of six pairs. Full runs alone ranged from 14.22 to 34.34 seconds in this follow-up. Compare times within each experiment.

We also counted how many training positions each block processed before the model reached its target, then summed across blocks. For F fresh rows per batch the count per epoch is `32,768 × (2 + 4 × F/32)`. The report shows the count relative to the paired full baseline. The three delayed runs on A used 90%, 100% and 100% of the baseline count. Extra epochs erased all block savings in two runs. This proxy excludes the output head, cache checks, correction, optimizer and validation. It does not measure FLOPs.

## How the correction works

A batch contains 32 independent windows grouped in sets of eight. The original schedule starts with three full epochs. Cache age, weight drift and a probe of hidden states on a training group determine whether the lower four blocks recompute 8, 16 or 32 rows per step for the next epoch. The cache refreshes fully at least once every three epochs. The upper two blocks always process the whole batch. Validation and testing always recompute the full network.

1. **Estimate hidden-state drift.** For fresh rows, subtract the cached output of the lower blocks from their current output. Average the differences by input byte value. Smooth each estimate with four pseudo-observations at the global mean. Grouping uses only input bytes.
2. **Adjust for weight changes.** Before the optimizer update, sample every 16th row of the embedding matrices and the attention and MLP output projections in the lower blocks. Groups from the same update can share a snapshot. Let dᵢ be the change in sampled weights since group i entered the cache, and u the mean change across fresh groups. Add the estimated shift for each byte to its cached state, scaled by `clip(dot(dᵢ, u) / (dot(u, u) + 1e-12), 0, 1.5)`.
3. **Route part of the backward signal.** Pass a fraction γ = 0.8 of the signal from stale rows through the same averaging operator to fresh positions. The term `γ × (response − stop_gradient(response))` is zero on the forward pass. The direct gradient on fresh rows is scaled by `1 + (32/F − 1) × (1 − γ)`. The cache and weight history are detached. This gradient is approximate because occurrences of the same byte can have different contexts.

See [correction.py](correction.py). The `combined` mode uses all three steps. The `unscaled` mode fixes the displacement coefficient at one and stores no weight snapshots. The original `adaptive` mode scales the fresh gradients by 32/F. The `shift`, `project` and `transport` modes isolate the forward shift, its projected version, and backward routing.

## Gradient checks outside the timing runs

We replayed the original cache for six seeds and captured the first step of each partially cached epoch. For each of 36 observations we compared six gradient estimates with a fresh full gradient using the same weights, batch and cache state, before clipping and AdamW. The reference gradients never fed into training. All six replays matched the original cache schedules. The largest validation discrepancy was below 0.000001 BPB. Observations from the same run are correlated.

| Estimator | Median relative L2 | Median cosine | Worst relative L2 | Steps with lower error than the original cache |
|---|---:|---:|---:|---:|
| Original cache | 1.008 | 0.654 | 1.537 | — |
| Forward shift only | 1.031 | 0.702 | 1.538 | 22/36 |
| Projected shift only | 0.988 | 0.697 | 1.539 | 27/36 |
| Backward routing only | 0.655 | 0.765 | 0.869 | 34/36 |
| Both corrections without history | 0.597 | 0.825 | 0.994 | 34/36 |
| Both corrections with history | 0.583 | 0.829 | 1.058 | 31/36 |

Relative L2 is `||g_est − g_full||₂ / ||g_full||₂`. Smaller values and a cosine closer to one indicate better agreement. Backward routing accounted for most of the error reduction. Weight history lowered the median by a further 2.2% compared with the same correction without history and improved 19 of 36 comparisons. The benefit of the extra storage was inconsistent.

The FP32 activation cache for 256 windows uses 16 MiB. Snapshots added up to 2.16 MiB in the main experiment. These figures exclude model weights, optimizer state, probe matrices and temporary buffers. Storage scales linearly with the number of positions reused. This implementation requires repeated examples and does not support one-pass training on a continuously changing stream.

## Reproduce the results

The benchmark ran on an Apple M1 GPU with MLX 0.32.5, Python 3.12.14 and NumPy 2.5.5. Training and tests were verified on Apple silicon. This project has no CUDA implementation.

### Rebuild the summaries and reports offline

Run from the repository root with Python 3.10 or later. These commands use only the standard library and the included measurements.

```sh
python3 analyze.py results > main-check.json
python3 analyze.py delayed > delayed-check.json
python3 render.py results delayed local-report.html
python3 sampling_report.py sampling > sampling-check.md
python3 sampling_report.py sampling --svg > cost.svg
```

### Repeat the experiments on Apple silicon

The downloader verifies SHA-256 hashes for the Lua 5.4.7 and fmt 11.1.4 source archives. We use Lua's C sources and the C++ tests from fmt. The source archives and trained weights are excluded from this repository. For offline use, place the verified archives at `data/lua.tar.gz` and `data/fmt.tar.gz` and skip the download step.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python corpus.py --data data --download
python bench.py --data data --out reproduction/main
python verify.py --data data --out reproduction/main
python followup.py --data data --out reproduction/delayed
python analyze.py reproduction/main > reproduction/main/summary.json
python analyze.py reproduction/delayed > reproduction/delayed/summary.json
python render.py reproduction/main reproduction/delayed reproduction/report.html
python sampling_bench.py --data data --out reproduction/sampling
python sampling_report.py reproduction/sampling > reproduction/sampling/README.md
python sampling_report.py reproduction/sampling --svg > reproduction/sampling/cost.svg
```

- The `results/`, `delayed/` and `sampling/` directories contain measurements and metadata. Use new output directories for new experiments. The benchmark scripts verify input hashes and skip completed runs when resuming. Keep a copy of the original code to analyze existing results after changes.
- `verify.py` reloads the ten main experiment checkpoints from seeds 611 and 621. It checks weight fingerprints, loss and accuracy on validation and test files. The original verification found zero change in BPB after reloading. See [the verification log](results/verified.json).
- The manifests in [results](results/manifest.json) and [delayed](delayed/manifest.json) record source and dataset hashes.

## Train on your own files

The example uses files prepared by `corpus.py`. Substitute your own paths, choose separate validation and test files, and use a new output directory for each run. The CLI splits files into non-overlapping 129-byte windows, removes exact duplicates during training data preparation, and rounds the training set down to complete batches of 32 windows. At least one batch is required. The `--limit` option caps the number of training windows after reading the files.

```sh
python local.py train --mode combined --warm 6 --epochs 12 --limit 64 \
  --train data/train/lua/lstrlib.c data/train/fmt/format-test.cc \
  --valid data/valid/lua/ltablib.c --out example
python local.py evaluate --model example --test data/test/lua/lutf8lib.c
```

To train with smaller batches, set `--mode balanced` or `--mode uniform` and specify a new output directory. Set `--warm 3` to match the sampling study. Both methods keep all layers active on the selected rows. They use no cache. The balanced sampler also [works independently with NumPy](selection.md).

Training writes `model.safetensors` and `run.json`. Evaluation checks the weight fingerprint. For a baseline, rerun with `--mode full` and a different output directory. The `--warm` option sets the number of full epochs before cache reuse or sampling. It leaves optimizer warm-up unchanged. A new CLI process can include compilation overhead. Use the paired scripts to compare timings.

## Limits

The model has six blocks, width 128, four attention heads and 1,268,736 parameters. Each split has 32,768 training targets per epoch, 12,288 validation targets and 16,384 test targets. A and B use different files from projects already examined in previous experiments. Training repeatedly visits the same windows. We measured next-byte prediction. We have no measurements for program correctness, cloud GPU cost, energy use or larger language models.

Each pair shares initial weights and group order. Timings include training, cache writes, weight snapshots, drift checks and validation after warming up the computational branches. They exclude data loading, initialization, testing, export and offline gradient diagnostics. Runtime varied even on the same device. Small timing differences require independent replication on the target hardware.

The project code uses the [MIT License](LICENSE). Downloaded source files retain their respective upstream licenses.
