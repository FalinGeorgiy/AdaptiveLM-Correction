# Does a smaller step for newly activated blocks help?

Use the curl and Abseil validation split as development data. The previous separate runs diverged even before the switch. To remove that source of variation, train **one** four-block prefix to update 3,072 on a fresh seed (638129). Branch from its exact weights, AdamW moments, step counters and loss scaler. Use the same remaining 1,024 batches and cosine tail. Keep all test scores out of this experiment.

Run these tails once in fixed order.

1. **grow** trains all blocks using the original learning rate.
2. **four** keeps the last twelve blocks at identity.
3. **ramp** trains all blocks and multiplies only the new blocks' AdamW learning rates by min(1, j / 128) / sqrt(12), where j starts at one after branching. This also scales their decoupled weight decay.

If 12 new residual changes were uncorrelated with equal variance, their sum would have 12 times the variance. Inverse square root scaling is a heuristic motivated by this calculation. Correlation, nonlinearities and gradient clipping can invalidate it. Ramping also changes the initial transient. This design tests both changes together.

The ramp passes the transition check if its validation BPB at step 3,200 is lower than growth and no higher than its own at 3,072. It passes the endpoint check if at step 4,096 it has no higher validation BPB and no lower accuracy than **both** alternatives. Report both checks separately, even on failure. Eight observations along a branch are repeated measurements. One shared prefix cannot estimate uncertainty across seeds.

Report elapsed seconds within each tail including validation. Exclude cloning and checking the branch state. Timings are descriptive, with fixed order, no checkpoint I/O and no comparison against an all-layer training run. Do not combine with earlier speed estimates.
