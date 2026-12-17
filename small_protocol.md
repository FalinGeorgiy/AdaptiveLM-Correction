# Small model development screen

**Question.** Does full depth eventually give a persistent advantage over four active blocks? This development pair cannot establish a speedup or authorize a larger run.

## First pair

Use the StreamLM byte Transformer, 12 blocks at width 96, four attention heads, sequence length 128. Both arms allocate 1,399,104 parameters. Four active blocks use 507,456. Seed 196907, four first then full. Both start from one fingerprint. The first four blocks use half-scale residual output projections, the rest start at exact identity. Full updates every block from step one. Four never updates the upper blocks. Use BF16 autocast, FP32 parameters, fused AdamW with betas (0.9, 0.95), weight decay 0.01, norm clip 1, 128 linear warm-up steps to 0.003, cosine decay to 0.0003. This recipe was motivated by the separate [M1 pilot](contexts/capacity-pilot/README.md).

Recreate the same 393,216 unique 129-byte rows from eight C/C++ projects in both arms. One pass in 6,144 updates of 64 rows, 50,331,648 next-byte predictions per arm. Each batch contains 32 rows per language. Exclude prior evaluation rows using the earlier studies, including two transfer archives. The prior training overlap is 179,606 rows. Nearby code and project effects may remain. Only the fixed hashes of the train and development signal arrays are accepted. Watch and final test are excluded from model scoring and selection. The data builder discards their indices to preserve the original RNG sequence.

Use the 256-row signal split every 256 updates. First joint target = at most 1.65 bits per byte and at least 69% next-byte accuracy on one check. The timer starts before model construction, includes validation, checkpoint writing, loading, weight hashing and rescoring, and stops after verifying the first eligible checkpoint. Continue to the end of the pass and verify again. Report misses. The four-block checkpoint is a shallow control even if unused identity layers are stored. Shared setup, input preparation, four warm-up updates on a discarded model and service startup cost are separate. Checkpoints in ephemeral storage are for reload verification only.

Look for a lead of at least 0.005 BPB with no lower accuracy for three consecutive checks and through the last check at matched updates. At matched elapsed times use the last measurement available in each arm, without interpolation or carrying either arm past its final measurement. Distinguish step and time effects. No early truncation, substitution of missing results, post-hoc threshold change or interval estimation from a single pair. If there is no sustained lead at the end, revisit the size and data horizon before searching for a switch.

Run on a CUDA system with PyTorch, BF16 and NumPy. Supply an empty output path. The download flag retrieves public tagged archives with pinned SHA-256 values.

```sh
python -Bu small_train.py --data data/small --download --out reproduction/small-01
```
