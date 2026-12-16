# Balanced mini-batch sampling

This experiment asks whether a smaller batch can retain more of the full gradient when the input distribution is balanced. The sampler uses fresh forward and backward passes on every selected row. It stores no previous activations and needs no teacher or validation data.

## Use the sampler

```python
import numpy as np
from sampler import sample_indices

rng = np.random.default_rng(42)
# Each row contains the inputs followed by the last next-byte target.
windows = rng.integers(256, size=(32, 129), dtype=np.uint8)
keep = sample_indices(windows, rng, candidates=16)
batch = windows[keep]
assert batch.shape == (24, 129)
```

The example requires only NumPy. Use a batch size divisible by four and at least two input bytes per row. Keep the RNG alive across steps or supply a fresh seed per step. A single candidate gives uniform sampling without feature scoring.

## Selection rule

Count input bytes and adjacent byte pairs in each window. Pairs map to 256 bins via `(131 * left + right) % 256`, so unrelated pairs can collide. The final target is excluded. Sample 16 partitions of the batch into four equal groups and pick the partition that minimizes the sum of squared distances between group and batch feature means. The implementation scores partitions via a row-by-row Gram matrix. Its memory cost grows quadratically with batch size. Choose one group uniformly at random to omit **after** choosing the partition. Preserve the order of the surviving windows.

For a fixed partition, each row occurs in exactly three of the four possible retained batches. With equal-length independent rows and a mean loss over tokens, averaging the four raw gradients gives the full-batch gradient. This holds for any choice of partition, including the one with the lowest score. It does not imply equality after clipping, equality of AdamW updates or faster convergence. Selecting the best single subset deterministically would lose the inclusion guarantee.

## Paired study plan

Use the original A and B files, six new seeds and three 12-epoch methods. The ordered triples below balance each method across timing positions within each split. F means 32 full rows, U means 24 uniform rows, B means 24 balanced rows. All methods use full batches for epochs 1–3. Subsampling applies in epochs 4–12.

| Split | Seed and run order | Seed and run order | Seed and run order |
|---|---|---|---|
| A | 631 F U B | 632 U B F | 633 B F U |
| B | 641 F B U | 642 B U F | 643 U F B |

Use identical initial weights, base batches, batch order and learning-rate schedules within each seed. Draw partitions with a separate random stream. Score and select on the CPU inside the training timer. Include all optimizer steps and full validation after every epoch. Exclude initialization, pre-run compilation, test evaluation and diagnostic gradients. Retain all runs. The full method processes 393,216 training targets. Each smaller-batch method processes 319,488 over the same 96 updates.

Use the same quality criterion as the [original experiment](protocol.md). Each seed's target is the best full validation BPB plus 0.03. A practical speedup requires a hit in every run, lower median time to target on each split, and mean test degradation at most 0.03 BPB per split. Leave the time to target missing on a miss. Report each method separately. Compare the two smaller-batch methods directly to distinguish feature selection from using fewer rows.

For a separate diagnostic, replay the three full epochs for each seed. On the first batch of epoch 4, evaluate all four possible omissions for each partition at the same weights. Compare root mean square relative L2 error against the full raw gradient, before clipping. Also report the error of the average of those four gradients. These are six diagnostic batches from two known splits, so any conclusion about training at scale requires further experiments.
