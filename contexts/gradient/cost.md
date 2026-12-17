# What limits the gradient policy?

Exploratory accounting for the frozen runs. The primary metric remains elapsed time through both verified exports. A positive time difference means the gradient arm took longer.

## Nominal depth

For N updates with F full updates, k sparse blocks and d full blocks, mean training depth is k + (d − k)F/N. Here F = N × 16/256 + 128. This counts block calls. It does not include evaluation, the output head, padding, device utilization, controller latency or model saving.

| Model | Sparse depth | Full depth | Full steps | Mean depth | Block calls vs fixed 4 | Block calls vs full |
|---|---:|---:|---:|---:|---:|---:|
| pilot | 4 | 12 | 640 | 4.6250 | 1.156× | 0.385× |
| code | 2 | 12 | 320 | 3.0417 | 0.760× | 0.253× |
| billion | 2 | 20 | 256 | 4.2500 | 1.062× | 0.212× |

At 20 blocks and 2,048 updates, matching the block count of fixed four with two sparse blocks would require at most 227 full updates. The policy spends 256. Even without switching overhead its average is 4.25 blocks. It needs a quality advantage over four or higher throughput per block to justify that work. A two-layer route cannot beat a qualifying fixed two in block count if any full updates are required.

## Direct comparison with the fastest eligible fixed model

Each row subtracts the matching fixed model's intervals from the gradient policy's intervals. Updates include graph warm-up, capture, moment snapshots and decisions. The export interval includes counter checks, weight transfer, hashing, writing, clearing, reloading, bitwise comparison and rescoring. Other time includes the common-copy check, regular development scores, graph management outside training and logging.

| Model | Seed | Reference | Δ pass s | Δ updates s | Δ export s | Δ other s | Ratio excluding both export intervals | Update cut to tie |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | 245477 | 6 | +5.031 | +1.760 | +0.251 | +3.020 | 0.863× | 17.63% |
| code | 245477 | 1 | +51.560 | +32.911 | +11.747 | +6.902 | 0.368× | 93.56% |
| code | 459677 | 1 | +51.500 | +33.405 | +11.635 | +6.460 | 0.370× | 92.48% |
| code | 663263 | 1 | +51.409 | +33.038 | +11.555 | +6.815 | 0.370× | 92.88% |
| billion | 245477 | 1 | +116.240 | +66.123 | +42.826 | +7.291 | 0.267× | 126.12% |
| billion | 459677 | 1 | +118.885 | +66.064 | +45.261 | +7.559 | 0.269× | 128.87% |
| billion | 663263 | 1 | +119.609 | +65.916 | +44.460 | +9.232 | 0.265× | 129.85% |

The counterfactual ratio subtracts the measured export intervals on both sides. A ratio above one means the gradient policy took less remaining time. It does not predict what removing checkpointing would do to execution. The last column is max(0, T_grad − T_fixed) / training_update_time_grad. A value above 100% means even removing all update time would not close the gap if all other costs were unchanged. A tie still needs the required quality.

## All time components

Medians are calculated separately within each model size. Reported peak memory includes the shared GPU base. The model exported by grad and prefix is always full size. Compact fixed models save only their retained weights. This is a material difference if the deployment requires the full number of blocks.

| Model | Arm | Mean training depth | Updates s | Export s | Other s | Pass s |
|---|---|---:|---:|---:|---:|---:|
| pilot | 1 | 1.000 | 8.483 | 0.072 | 0.806 | 9.360 |
| pilot | 2 | 2.000 | 11.711 | 0.129 | 1.386 | 13.226 |
| pilot | 3 | 3.000 | 15.087 | 0.161 | 1.791 | 17.039 |
| pilot | 4 | 4.000 | 20.019 | 0.196 | 2.141 | 22.356 |
| pilot | 5 | 5.000 | 23.433 | 0.242 | 2.745 | 26.420 |
| pilot | 6 | 6.000 | 26.782 | 0.307 | 3.318 | 30.407 |
| pilot | 10 | 10.000 | 41.879 | 0.521 | 5.364 | 47.764 |
| pilot | 12 | 12.000 | 50.197 | 0.544 | 6.107 | 56.848 |
| pilot | prefix | 4.625 | 23.159 | 0.530 | 6.052 | 29.741 |
| pilot | grad | 4.625 | 28.543 | 0.558 | 6.338 | 35.438 |
| code | 1 | 1.000 | 22.283 | 1.583 | 1.089 | 24.959 |
| code | 2 | 2.000 | 38.200 | 2.782 | 1.751 | 42.903 |
| code | 3 | 3.000 | 54.128 | 3.737 | 2.235 | 60.166 |
| code | 4 | 4.000 | 68.986 | 4.862 | 2.839 | 76.551 |
| code | 5 | 5.000 | 85.126 | 6.103 | 3.454 | 94.756 |
| code | 6 | 6.000 | 100.395 | 6.911 | 4.143 | 111.457 |
| code | 10 | 10.000 | 164.251 | 11.848 | 6.596 | 182.734 |
| code | 12 | 12.000 | 196.303 | 13.795 | 7.711 | 217.644 |
| code | prefix | 3.042 | 54.772 | 14.385 | 7.738 | 76.398 |
| code | grad | 3.042 | 55.348 | 13.246 | 7.904 | 76.458 |
| billion | 1 | 1.000 | 26.185 | 2.956 | 0.878 | 30.030 |
| billion | 2 | 2.000 | 46.289 | 5.251 | 1.112 | 52.653 |
| billion | 3 | 3.000 | 66.888 | 7.378 | 1.635 | 76.172 |
| billion | 4 | 4.000 | 86.187 | 9.863 | 2.168 | 98.218 |
| billion | 5 | 5.000 | 107.684 | 11.485 | 2.523 | 122.099 |
| billion | 6 | 6.000 | 128.043 | 13.544 | 2.700 | 144.403 |
| billion | 10 | 10.000 | 208.710 | 22.887 | 4.541 | 236.848 |
| billion | 20 | 20.000 | 407.737 | 45.759 | 8.583 | 461.770 |
| billion | prefix | 4.250 | 91.407 | 45.367 | 9.535 | 146.710 |
| billion | grad | 4.250 | 92.166 | 47.417 | 8.448 | 149.268 |

## Selection stability

Each row is one training run. Masks describe sparse updates only. Layers are numbered from one. The anchor layer is always present. High gradient agreement may reflect the most recently active path. It does not directly measure the gain from replacing a block.

| Model | Seed | Periods | Changes | Distinct masks | Modal sparse mask | Uses |
|---|---:|---:|---:|---:|---|---:|
| pilot | 245477 | 32 | 16 | 14 | 1, 6, 7, 8 | 7 |
| code | 245477 | 12 | 3 | 3 | 1, 2 | 6 |
| code | 459677 | 12 | 4 | 4 | 1, 2 | 9 |
| code | 663263 | 12 | 1 | 2 | 1, 2 | 11 |
| billion | 245477 | 8 | 1 | 2 | 1, 20 | 7 |
| billion | 459677 | 8 | 1 | 2 | 1, 19 | 7 |
| billion | 663263 | 8 | 0 | 1 | 1, 20 | 8 |

Total reported charge for the completed allocations was USD 1.588037 before promotions. Shared overhead is billed even when it falls outside the per-arm clocks.

[1.40M parameters, byte pilot](pilot.md) · [297M parameters, code tokens](code.md) · [1.024B parameters, code tokens](billion.md)
