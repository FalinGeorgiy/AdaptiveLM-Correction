# Wide pilot on Tesla T4

Each network has 113,849,856 parameters. See the [environment, orders and input hashes](manifest.json), [timing records](runs/) and [table scores](controls.json).

## Time and quality

Times are medians, including validation. Quality columns are means. Lower bits per byte (BPB) and higher next-byte accuracy are better. The table uses the smoothed probabilities directly. We did not time it.

| Split | Mode | Updates | Total | Weight construction | Best valid BPB | Test BPB | Test accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| A | full | 96 | 102.271 s | 0.000 s | 3.9169 | 4.0153 | 31.45% |
| A | wide | 8 | 11.194 s | 0.215 s | 2.8314 | 3.0737 | 50.93% |
| A | table | 0 | — | — | — | 3.0242 | 51.29% |
| B | full | 96 | 113.453 s | 0.000 s | 4.2970 | 4.0859 | 29.64% |
| B | wide | 8 | 11.454 s | 0.225 s | 3.6320 | 3.2220 | 47.43% |
| B | table | 0 | — | — | — | 3.1419 | 48.30% |

## Paired comparisons

A win requires less time, final validation BPB no higher than the reference's best and no regression in either test metric. Full gets its first validation time within 0.03 BPB of its own best. Each ratio divides reference time by candidate time before taking the median.

| Split | Candidate | Reference | Wins | Median paired ratio |
|---|---|---|---:|---:|
| A | wide | full | 1/1 | 9.14× |
| B | wide | full | 1/1 | 9.08× |

## Individual pairs

The first two measurements show the random baseline after exactly eight updates. Each candidate uses eight updates or zero for direct. A failed check is listed with its reference.

| Seed | Candidate | Full at 8 steps | Full valid BPB at 8 | Candidate time | Valid BPB | Test BPB | Test accuracy | vs. count | vs. full | Failed checks |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 731 | wide | 9.166 s | 5.5929 | 11.194 s | 2.8314 | 3.0737 | 50.93% | — | 9.14× | None |
| 741 | wide | 10.930 s | 5.5647 | 11.454 s | 3.6320 | 3.2220 | 47.43% | — | 9.08× | None |
