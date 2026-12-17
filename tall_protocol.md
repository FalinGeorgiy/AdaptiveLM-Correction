# Does a threefold gain persist over 100 million code tokens?

This is a new development experiment. The gradient policy and the k = 2 training schedule follow [the previous large runs](gradient_protocol.md). We change the model, horizon, learning rate, source projects and context packing. Compare arms within this experiment. Differences between experiments cannot identify the effect of data volume alone.

## Training and evaluation

Use [the frozen order](tall_plan.py) for three fresh paired seeds 137873, 539261 and 947851. Reverse the first order on the second seed. All arms on a seed share one accelerator, one shuffled stream and a bitwise-checked starting state before trimming. Start from scratch. Use the same architecture at every step of the full baseline, 24 pre-norm decoder blocks of width 320 with five 64-dimensional heads, GELU FFN width 1,280, learned positions, 4,096 tokens, untied embeddings and 32,223,360 parameters. The first four residual branches are scaled. Higher blocks start as identities. The full model can train all blocks immediately. There is no independent tuning per arm.

Use 12,288 updates with 64 rows and 128 real next-token targets per row. All 100,663,296 targets per arm count towards the loss. AdamW, global 128-step warm-up to 0.0006 followed by cosine decay to 10% of peak, betas 0.9 and 0.95, weight decay 0.01, gradient clipping at one, BF16 autocast, deterministic algorithms and CUDA Graphs for every route. No distillation. All selection uses training data only.

Fixed controls use 1, 2, 3, 4, 6, 8, 12 and 24 layers. Remove unused layers before training. Grad and prefix both evaluate and export all 24 layers. They use 16 full updates at the start of every 256-step period and the last 128 updates at full depth. Otherwise use two blocks. Grad keeps block 1 and selects another by the same moment-based gradient coherence score as before. Prefix always keeps blocks 1 and 2. Both execute 896 full and 11,392 sparse updates, averaging 3.6042 blocks per step. Their relative performance tests the value of the score.

## New corpus

Use [six pinned releases](tall_data.py) of FFmpeg, PostgreSQL, PHP, Godot, Blender and OpenCV, with no local source upload. Keep only the specified C or C++ files of 256 to 2,000,000 bytes. Remove selected dependency, test and generated files. Partition by a hash of project and file path modulo 20. Reserve bucket zero without scoring it. Use bucket one for development and the rest for training. Fit a lossless lexical vocabulary on the first 524,288 training bytes per project. The split protects file identities. The tokenizer may see training files not selected for updates.

Tokenize each file separately. Take nonoverlapping 129-token rows within files and drop incomplete tails. Discard duplicates by SHA-256 of the last 128 token IDs encoded as little-endian unsigned 16-bit integers. Keep the first occurrence globally. Verify the archive hashes, lexicon hash and counts. Uniformly sample 393,216 training rows and 512 development rows per language without replacement. Shuffle training rows independently by language, with 32 of each per batch. Report project counts and actual decoded target bytes. Repeated snippets and related implementations can remain. No claim of semantic deduplication.

## Two pass comparisons and one time-to-quality comparison

1. **Threefold pass test.** On each seed require T_full / T_grad ≥ 3 and accuracy_grad ≥ accuracy_full − 0.020. Both must hold on all three seeds. Also show the same comparison for prefix.
2. **Strong fixed comparison.** On each seed require accuracy_grad within two absolute percentage points of the most accurate fixed endpoint and T_grad strictly smaller than the fastest fixed model meeting this floor. Require all three seeds. Report BPB without using it to change the floor. Report grad versus prefix separately. A fixed comparator chosen per seed is an oracle benchmark.
3. **Common checkpoint target.** Require BPB ≤ 1.65 and next-token accuracy ≥ 55% on the same verified checkpoint. Evaluate development every 256 updates. Save, clear, reload, compare weights bitwise and rescore every 1,536 updates. Take the earliest qualifying verified checkpoint. Report misses separately without interpolation. Compare grad with full and with the earliest fixed hit. No claim about convergence.

The pass clock includes copying, checks, ranking, graph capture, switches, model writing and reloads. Exclude one shared data build, initial CPU construction, transfer of the common GPU base and a disposable warm-up. Report the service bill separately, including hardware probes. The peak PyTorch allocation includes the shared GPU base. Replication units are paired runs, never individual tokens. Include failures without changing the registered criteria. Do not select or substitute seeds based on results.

The hardware screen uses synthetic batches only, with the same model, optimizer and backend. Estimate per-seed update time from median step times at 2, 6 and 24 layers using piecewise linear interpolation and extrapolation to one layer. Include full pulses. Compare projected charges at current rates and allow for shared setup. The hardware screen does not contribute to any quality comparison.

## Reproduction

Run each command in a fresh directory with this repository on PYTHONPATH. Replace SEED by a listed integer. Training downloads and checks public source releases and requires a CUDA device. The initial budget covers one pass only. A 300M study would require additional data or explicitly reported repeats, a new LR horizon and a separate allocation. Temporary exports here contain model weights only.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -Bu -m tall_speed
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -Bu -m tall_train SEED
```
