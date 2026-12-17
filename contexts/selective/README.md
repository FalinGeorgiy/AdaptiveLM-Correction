# Selective training on one RTX A6000 per comparison

The experiment asks whether selective updates can beat a strong fixed prefix when a loss of up to two percentage points in development accuracy is acceptable. The registered comparison failed on both dense studies and on the small expert study. The fastest fixed prefix on a seed is an oracle comparator chosen after measurement. The fastest single recipe meeting the floor on every observed seed is also exploratory. A deployment choice needs independent confirmation.

| Study | Best single eligible recipe by median time | Primary wins over qualifying fixed reference | Checks |
|---|---|---:|---|
| [1.40M byte model](small.md) | 5 | 0/4 | [CSV](small.csv) · [Curves](small.svg) |
| [297M code tokens](tokens.md) | 4 | 0/4 | [CSV](tokens.csv) · [Curves](tokens.svg) |
| [Small expert study](mixture.md) | M5 | 0/4 | [CSV](mixture.csv) · [Curves](mixture.svg) · [Loads](loads.csv) |

## Dense models

Numbers denote fixed prefixes. Every8 and every4 train four blocks except on every eighth or fourth step, when they train all twelve. Freeze stops updating the first ten blocks and the input after the first eighth of the budget. All three are evaluated on all twelve blocks. One stream, initialization and hardware allocation per paired seed. All arms use AdamW, CUDA Graphs and deterministic algorithms. Medians use four runs. Worst loss is in absolute percentage points relative to the most accurate fixed prefix on the same seed.

| Model | Schedule | Active at evaluation | Pass s | Accuracy | BPB | Worst loss (pp) | Within 2 pp |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.4M byte | 4 | 507,456 | 25.39 | 67.201% | 1.7270 | 2.423 | 1/4 |
| 1.4M byte | 5 | 618,912 | 30.10 | 67.525% | 1.7144 | 1.917 | 4/4 |
| 1.4M byte | 6 | 730,368 | 34.31 | 67.738% | 1.6911 | 1.657 | 4/4 |
| 1.4M byte | 10 | 1,176,192 | 54.05 | 68.849% | 1.6305 | 0.864 | 4/4 |
| 1.4M byte | 12 | 1,399,104 | 64.41 | 69.191% | 1.6211 | 0.153 | 4/4 |
| 1.4M byte | every8 | 1,399,104 | 31.38 | 67.096% | 1.7407 | 2.515 | 1/4 |
| 1.4M byte | every4 | 1,399,104 | 36.47 | 67.192% | 1.7301 | 2.292 | 1/4 |
| 1.4M byte | freeze | 1,399,104 | 33.90 | 61.433% | 2.0380 | 8.936 | 0/4 |
| 297M token | 4 | 106,926,336 | 38.57 | 38.045% | 2.5540 | 0.000 | 4/4 |
| 297M token | 5 | 130,728,576 | 45.40 | 37.731% | 2.5707 | 0.482 | 4/4 |
| 297M token | 6 | 154,530,816 | 50.26 | 37.251% | 2.5842 | 1.142 | 4/4 |
| 297M token | 10 | 249,739,776 | 72.48 | 36.819% | 2.6160 | 1.447 | 4/4 |
| 297M token | 12 | 297,344,256 | 83.41 | 36.459% | 2.6303 | 1.684 | 4/4 |
| 297M token | every8 | 297,344,256 | 46.82 | 37.362% | 2.6006 | 1.183 | 4/4 |
| 297M token | every4 | 297,344,256 | 52.61 | 37.258% | 2.5915 | 0.942 | 4/4 |
| 297M token | freeze | 297,344,256 | 46.86 | 25.057% | 3.1514 | 13.427 | 0/4 |

The byte model saw 50,331,648 target bytes per run. The larger model saw 654,758 to 657,824 non-padding targets with a code vocabulary built from training windows. A twelve-block evaluation uses all 297,344,256 parameters. The four-block path uses 106,926,336. The tokenizer, optimizer schedule, data budget and architecture differ across studies. Do not compare their accuracy values or infer a scaling law.

## One shared and four routed experts

Each token uses one shared path and one of four routed paths. All models in this separate study saw 1,572,864 target bytes per seed. The selective MoE took 8.114 s compared with 11.074 s for full MoE and 4.917 s for fixed five-layer MoE. All four hybrids met the accuracy floor. The fastest qualifying fixed prefix won every time. The hybrid and fixed five execute the same number of training block calls. The hybrid also evaluates all twelve blocks and captures two graphs. These measurements do not separate the costs of individual operations.

## Interpreting the evidence

- The floor uses accuracy alone and does not guarantee equal likelihood or generated-code quality. The signal split is used repeatedly. Watch and test remain closed.
- The clocks include graph recording, switching, development evaluation, checkpoint writing, reload and rescoring. Only final checkpoints are exported. The curves show intermediate validation times. They cannot establish verified time to convergence.
- These are prefixes of a shared network without independent per-depth tuning. A physically smaller model could lower transfer and export time further.
- The next comparison needs a training horizon where deeper models have a repeatable advantage. Match or tune fixed five and six with the same search budget. Select the depth on development data, then evaluate the frozen recipe on new paired seeds and projects. Require a joint accuracy and BPB target before claiming a time-to-quality gain.

[Measured cost components and fees](cost.md) · [Dense protocol](../../selective_protocol.md) · [Tokenization](../../selective_tokens.md) · [Expert protocol and two failed warm-ups](../../moe_protocol.md) · [Reproduction](../../README.md#reproduce-the-rtx-a6000-experiments)
