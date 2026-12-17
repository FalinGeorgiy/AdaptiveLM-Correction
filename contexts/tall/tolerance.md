# What if the loss allowance is six points?

**Exploratory analysis.** The six-point allowance was proposed after observing the first long pair. The [registered two-point decision](README.md) is unchanged. The two early studies originally specified the two-point fixed control comparison. Applying a 3× test to them here is retrospective.

Loss is the reference accuracy minus candidate accuracy, in absolute percentage points. Negative means the candidate was more accurate. Each row gives the worst loss across paired seeds and the median of within-seed time ratios. The 3× count requires a threefold reduction in pass time relative to full depth and a loss within the allowance relative to full depth on the same seed. Eligibility uses the most accurate fixed endpoint. A strict win requires eligibility and a shorter pass than the fastest eligible fixed model on that seed. Each study has three seeds.

| Model | Arm | Allowance (pp) | Full / arm | Worst loss vs full | 3× count | Worst loss vs best | Eligible | Fastest depths in seed order | Fixed / arm | Strict wins |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 32M | grad | 2 | 3.867× | +6.319 | 0/3 | +6.319 | 0/3 | 6, 8, 6 | 1.208× | 0/3 |
| 32M | grad | 6 | 3.867× | +6.319 | 1/3 | +6.319 | 1/3 | 2, 2, 2 | 0.576× | 0/3 |
| 32M | prefix | 2 | 3.946× | +4.856 | 0/3 | +4.856 | 0/3 | 6, 8, 6 | 1.201× | 0/3 |
| 32M | prefix | 6 | 3.946× | +4.856 | 3/3 | +4.856 | 3/3 | 2, 2, 2 | 0.577× | 0/3 |
| 297M | grad | 2 | 2.852× | -1.488 | 0/3 | +1.647 | 3/3 | 1, 1, 1 | 0.326× | 0/3 |
| 297M | grad | 6 | 2.852× | -1.488 | 0/3 | +1.647 | 3/3 | 1, 1, 1 | 0.326× | 0/3 |
| 297M | prefix | 2 | 2.858× | -1.556 | 0/3 | +1.520 | 3/3 | 1, 1, 1 | 0.328× | 0/3 |
| 297M | prefix | 6 | 2.858× | -1.556 | 0/3 | +1.520 | 3/3 | 1, 1, 1 | 0.328× | 0/3 |
| 1.024B | grad | 2 | 3.100× | -3.149 | 3/3 | +1.797 | 3/3 | 1, 1, 1 | 0.204× | 0/3 |
| 1.024B | grad | 6 | 3.100× | -3.149 | 3/3 | +1.797 | 3/3 | 1, 1, 1 | 0.204× | 0/3 |
| 1.024B | prefix | 2 | 3.162× | -2.839 | 3/3 | +2.389 | 2/3 | 1, 1, 1 | 0.205× | 0/3 |
| 1.024B | prefix | 6 | 3.162× | -2.839 | 3/3 | +2.389 | 3/3 | 1, 1, 1 | 0.205× | 0/3 |

## Long pairs at six points

| Seed | Arm | Full / arm | Loss vs full (pp) | 3× rule | Loss vs best (pp) | Fastest eligible depth | Fixed / arm | Strict win |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 137873 | grad | 4.162× | +6.261 | False | +6.261 | 2 | 0.569× | False |
| 137873 | prefix | 4.139× | +4.807 | True | +4.807 | 2 | 0.566× | False |
| 539261 | grad | 3.867× | +5.749 | True | +5.749 | 2 | 0.578× | False |
| 539261 | prefix | 3.861× | +4.856 | True | +4.856 | 2 | 0.577× | False |
| 947851 | grad | 3.863× | +6.319 | False | +6.319 | 2 | 0.576× | False |
| 947851 | prefix | 3.946× | +4.628 | True | +4.628 | 2 | 0.588× | False |

A wider allowance also admits faster compact models. Each fixed control is compared at its own export depth. A change in the pass criterion cannot change the measured BPB or time to a previously specified common checkpoint target.

The [32M study](README.md) used 100.66 million real tokens per arm. The [297M](../gradient/code.md) and [1.024B](../gradient/billion.md) studies used approximately 1.97 and 1.31 million. Hardware, architecture, packing, datasets and update counts differ. These comparisons describe each workload separately. They do not measure scaling at matched exposure or the quality of generated code.

## Planning a longer check

A packed 100,663,296-target run with batch 8 and 128 targets per row would take 98,304 updates per arm. As a sensitivity calculation, hold the measured average update seconds per arm on RTX A6000 constant. Multiply each recorded update clock by 98,304 divided by its measured step count, sum across seeds and divide by 3,600. Use the archived [hardware screen quote](quotes.json) only as an example hourly price.

| Model | Update multiplier | Full only, GPU h per seed | Ten arms, three seeds, GPU h | Illustrative update USD |
|---|---:|---:|---:|---:|
| 297M | 32× | 1.744 | 22.378 | 16.00 |
| 1.024B | 48× | 5.435 | 50.432 | 36.06 |

No additional jobs are included here. This extrapolation excludes checking, export, shared startup and failures. Packing, batch size, hardware utilization, graph reuse and the relative weight of the last full updates can change throughput. These numbers should not be used as a spending cap or interpreted as evidence about future quality.

Before a longer study, freeze the allowance and a joint target on separate development data. Benchmark the packed workload and batch size at the new width. Include independently tuned fixed depths and a simple prefix control. Compare on fresh paired seeds in alternating order and keep a separate file split for the locked recipes. A 100M-target pass on 1.024B parameters would still expose the model to about 0.098 targets per parameter. Longer horizons and direct tests of executable code remain necessary to assess production use.
