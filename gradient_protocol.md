# Gradient-guided routing versus compact fixed depth

Freeze this development protocol before spending on the new series. Earlier measurements motivated the horizons and thresholds. No training on evaluation data, no distillation and no access to watch or test. These runs cannot establish convergence, code generation quality or pretraining economics.

## Design

Use [the schedule](gradient_plan.py) and [training code](gradient_train.py). One RTX A6000 per paired seed, PyTorch 2.6.0 CUDA 12.4, NumPy 2.2.2, deterministic algorithms and CUDA Graphs for every route. Use AdamW with global linear warm-up for 128 steps, cosine decay to 10% of peak, gradient clipping at one, BF16 autocast and FP32 master parameters. All candidates start from the same GPU base on each seed with exact comparison before trimming. All blocks above the first four start as identities. Share input order across arms. Use the same verified C/C++ mixture with signal for reporting only. Sample batches without replacement. The 4,096-entry training-only tokenizer and BPB convention follow [the earlier study](selective_tokens.md) at both larger sizes.

| Model | Width | Blocks | Parameters | Batch | Updates | Peak LR | Sparse blocks | Joint checkpoint target |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| pilot | 96 | 12 | 1,399,104 | 32 | 8,192 | 0.003 | 4 | BPB ≤ 1.80 and byte accuracy ≥ 65% |
| code | 1,408 | 12 | 297,344,256 | 8 | 3,072 | 0.0003 | 2 | BPB ≤ 2.55 and token accuracy ≥ 38% |
| billion | 2,048 | 20 | 1,024,045,056 | 8 | 2,048 | 0.0003 | 2 | BPB ≤ 2.55 and token accuracy ≥ 38% |

Use seed 245477 alone for the byte pilot to exercise all paths. Use 245477, 459677 and 663263 for each token model, reversing all arms in the second seed and using a third permutation. No substitution of failed trials. Larger runs are system and early-training checks whatever the pilot outcome. Keep each paired job together. Include incomplete results separately if the service or cost cap prevents completion. Do not select winners from incomplete pairs.

## Controller

Every 256 updates train every block for the first 16. For each block collect AdamW moments of the two residual output weight matrices, immediately before and after the 16 updates. Both moments use clipped gradients. With β₁ = 0.9 and β₂ = 0.95, recover the exponentially weighted gradient mean m and sum of second moments v over just those n = 16 updates.

    m = (m_after − β₁ⁿ m_before) / (1 − β₁ⁿ)
    v = sum(v_after − β₂ⁿ v_before) / (1 − β₂ⁿ)
    score = sum(m²) / max(v, 1e−30)

Sum across both matrices. A sustained direction has a larger score than alternating signs of similar magnitude. The decay rates differ, so this is not a probability or a bound on progress. It does not estimate the causal value of removing a block. Always keep block zero. Select the remaining highest scores with earlier indices winning ties. Execute the chosen blocks in network order for the rest of the period. Override the last 128 training updates with full depth. Retain all optimizer states. Record the scores and masks, actual graph captures and per-block update counts. The controller does not use evaluation results.

Compare **grad** with **prefix**, which has exactly the same timing of full updates and training block calls but always takes the bottom k blocks. Prefix avoids moment snapshots and ranking. Also train compact fixed 1, 2, 3, 4, 5, 6, 10 and full models, physically trimming unused blocks before training and saving. Evaluate both intermittent schedules at full depth. There is no separate per-arm hyperparameter tuning.

## Decision and clocks

The primary result is a fixed-budget comparison. Within each seed, require grad to finish strictly sooner than the fastest fixed model whose final accuracy is within two absolute percentage points of the highest fixed final accuracy. Apply the same floor to grad. Require success on every planned seed for that size. Report BPB independently. Separately test whether grad improves on prefix. These are development results with an oracle fixed comparator.

Score every 256 updates. At half and final budget save, clear and reload weights, compare parameters bitwise and rescore. Use the first of those two verified checkpoints satisfying both table thresholds for a separate time-to-target comparison. Report misses. Do not interpolate, pool architectures, replace a miss with the time limit or infer convergence. The checkpoint includes the deployable model weights, not a resumable optimizer.

Timing starts before model copying and comparison. Include controller ranking, full pulses, synchronization, graph construction, all checks and both exports. Exclude source downloads, preprocessing, initial CPU construction, transfer of the shared base and disposable warm-up. The peak PyTorch allocation includes the common GPU base and all cached routes. It cannot be used as a standalone deployment memory estimate. Report actual service costs separately. Pair ratios before summarizing. Three seeds yield descriptive evidence only.

Run each seed in a fresh directory with this repository on PYTHONPATH. Replace SIZE and SEED with an entry above. This command downloads the public source archives and requires GPU resources.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -Bu -m gradient_train SIZE SEED
```
