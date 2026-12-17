# Proposed development comparison of two growth rules

These are candidate rules only. The fixed-depth and fork runners do not execute this study.

Proceed only after a sustained matched-step lead and better final quality for twelve blocks in the [capacity screen](small_protocol.md). Reuse its inputs, initialization, seed, optimizer, check grid and joint target unchanged. These are exploratory variants, chosen after seeing preliminary capacity curves. No tuning on watch or final test.

- **Late.** Train four blocks through step 5,376 (87.5% of the pass). Activate the upper eight together for 768 steps. At a short/full step ratio near 0.4, equal step counts would give a time ratio of roughly 0.475 before overhead. The short full-depth tail may be insufficient.
- **Automatic.** Check the separate 512-window CPython/Arrow tune partition from the earlier capacity pilot. These rows were excluded from the new training and signal pools. Every 256 updates while shallow, measure the BPB gain over 1,024 updates. From step 2,048 onward, two consecutive gains below 0.10 activate all remaining blocks on the following update. Never force a switch. Controller data reconstruction and evaluations count toward this arm. The controller cannot see the development target. The pilot tune distribution differs from the expanded mixture.

Require exact equality of shallow and full logits on a two-row probe before activation. Preserve the existing AdamW state and use the same global rate with fresh moments for new blocks. Verify all counters. A growth checkpoint can qualify only after a full-depth update. A schedule that never expands remains a shallow result. Keep both variants and all misses. Compare final development accuracy, BPB and verified target times. Use the same model of GPU. Timings across allocations are exploratory and demand a same-allocation replication with randomized order. No ratio is reported for a missed target. These diagnostics cannot certify a twofold gain.
