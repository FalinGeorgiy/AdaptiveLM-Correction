# Learning rates by block age

The full and original staged controls come from previous allocations. Ratios divide the full reference time by the time to the same verified target. No ratio is reported for a miss.

| Schedule | Final BPB | Accuracy | Peak MiB | Pass (s) | Target step | Verified target (s) | Time ratio to reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 1.609052 | 69.388% | 777.8 | 242.589 | 5,376 | 210.117 | reference |
| Original staged | 1.722847 | 67.703% | 777.8 | 154.255 | miss | — | — |
| Renewed staged | 1.714672 | 67.651% | 777.8 | 178.700 | miss | — | — |
| Early | 1.688988 | 67.938% | 777.8 | 259.862 | miss | — | — |

- Renewed vs original staged missed endpoint parity. BPB change -0.008175, accuracy change -0.052 percentage points.
- Renewed vs full missed endpoint parity. BPB change +0.105620, accuracy change -1.736 percentage points.
- Early vs full missed endpoint parity. BPB change +0.079936, accuracy change -1.450 percentage points.

The renewed arm keeps activation steps fixed and changes only the rate schedule of new groups and optimizer grouping. Early activates all remaining blocks after step 512. The choices were informed by this development seed. No independent test or ordinary-initialization comparison was performed.

[Protocol](../../small_local.md) · [Raw log](local.log) · [Job](local.json)

API-attributed job cost USD 0.113668 before promotions.
