# Three-byte initialization study plan

We compare four fixed ways of fitting the same six-block byte Transformer on the [existing splits](samples.py). The two primary comparisons are against the previous four-epoch recipe. The random baseline provides continuity with the [earlier study](count_protocol.md).

| Method | Training statistics encoded | Full AdamW updates | Peak learning rate |
|---|---|---:|---:|
| full | None | 96 | 0.002 |
| count | Up to two bytes | 32 | 0.00075 |
| context | Up to three bytes | 8 | 0.000002 |
| direct | Up to three bytes | 0 | None |

The direct method estimates weights from data and never constructs an optimizer. Context performs one additional epoch with cosine decay and no warm-up. Both use the same statistical fit. The earlier recipes keep their own schedules. Every mode returns an ordinary [LM](model.py) with 1,268,736 parameters. No external weights, teacher outputs or additional inference tables are used.

## Design

- Keep A and B separate. Use the eight seeds and balanced treatment order in [context_design.py](context_design.py). Every method occupies each position once per split. Check initial random parameter hashes across all arms and the order of every common epoch for all gradient methods.
- Use identical windows for each seed, with 32,768 training, 12,288 validation and 16,384 test targets per split. Fit all byte codes, context rankings and distributions solely on training windows. No transitions cross rows.
- Warm each method on a training subset before measurements. Time from model construction through the last synchronized validation, including hashes of the random start, count collection, projection, all AdamW work and all scheduled validations. Validate direct once. Exclude shared data preparation, test evaluation, final digest and checkpoint I/O. Reload every checkpoint and verify its digest and test scores.
- Compare each candidate's total time with count's complete four epochs and separately with the first full epoch within 0.03 BPB of full's best validation BPB. For a strict win require less time, final validation BPB at or below the reference's best, final test BPB no higher and final test accuracy no lower. Apply no quality tolerance. Report every seed, median paired time ratios and mean test scores. Also score the exact three-byte distribution separately.
- Analyze each device independently. Retain all completed trials and disclose interruptions. A failed runtime or changed input requires a clean run. Do not select only fast seeds or combine accelerator timings.

## Limits

Development used both validation splits to compare frequency and predictive gain, context budgets and learning rates. Earlier studies also used the same test files. Treat this as a repeated small benchmark. The four direct trials time the same deterministic predictions with different unused random weights. They are not independent evidence about generalization. The experiment measures total fitting time, not optimizer throughput or correctness of generated code.
