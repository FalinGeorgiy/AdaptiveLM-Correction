# Three-byte initialization on Tesla T4

Each network has 1,268,736 parameters. See the [environment, orders and input hashes](manifest.json), [timing records](runs/) and [table scores](controls.json).

## Time and quality

Times are medians, including validation. Quality columns are means. Lower bits per byte (BPB) and higher next-byte accuracy are better. The table uses the smoothed probabilities directly. We did not time it.

| Split | Mode | Updates | Total | Weight construction | Best valid BPB | Test BPB | Test accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| A | full | 96 | 2.605 s | 0.000 s | 3.7059 | 3.8687 | 33.29% |
| A | count | 32 | 0.981 s | 0.046 s | 3.0686 | 3.2741 | 46.54% |
| A | context | 8 | 0.349 s | 0.065 s | 2.8074 | 3.0302 | 51.25% |
| A | direct | 0 | 0.125 s | 0.070 s | 2.8110 | 3.0328 | 50.87% |
| A | table | 0 | — | — | — | 3.0242 | 51.29% |
| B | full | 96 | 2.628 s | 0.000 s | 4.1552 | 3.9310 | 31.42% |
| B | count | 32 | 1.023 s | 0.050 s | 3.8543 | 3.4388 | 42.75% |
| B | context | 8 | 0.402 s | 0.083 s | 3.5359 | 3.1518 | 47.94% |
| B | direct | 0 | 0.130 s | 0.073 s | 3.5324 | 3.1512 | 47.97% |
| B | table | 0 | — | — | — | 3.1419 | 48.30% |

## Paired comparisons

A win requires less time, final validation BPB no higher than the reference's best and no regression in either test metric. Full gets its first validation time within 0.03 BPB of its own best. Count uses its full four epochs. Each ratio divides reference time by candidate time before taking the median.

| Split | Candidate | Reference | Wins | Median paired ratio |
|---|---|---|---:|---:|
| A | context | count | 4/4 | 2.87× |
| A | context | full | 4/4 | 5.61× |
| A | direct | count | 4/4 | 8.01× |
| A | direct | full | 4/4 | 16.92× |
| B | context | count | 4/4 | 2.57× |
| B | context | full | 4/4 | 4.12× |
| B | direct | count | 4/4 | 7.54× |
| B | direct | full | 4/4 | 13.00× |

## Individual pairs

The first two measurements show the random baseline after exactly eight updates. Each candidate uses eight updates or zero for direct. A failed check is listed with its reference.

| Seed | Candidate | Full at 8 steps | Full valid BPB at 8 | Candidate time | Valid BPB | Test BPB | Test accuracy | vs. count | vs. full | Failed checks |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 711 | context | 0.319 s | 5.6764 | 0.430 s | 2.8074 | 3.0310 | 51.19% | 3.33× | 4.58× | None |
| 711 | direct | 0.319 s | 5.6764 | 0.183 s | 2.8110 | 3.0328 | 50.87% | 7.83× | 10.76× | None |
| 712 | context | 0.275 s | 5.7032 | 0.356 s | 2.8069 | 3.0289 | 51.34% | 2.70× | 5.45× | None |
| 712 | direct | 0.275 s | 5.7032 | 0.117 s | 2.8110 | 3.0328 | 50.87% | 8.19× | 16.50× | None |
| 713 | context | 0.283 s | 5.7049 | 0.342 s | 2.8079 | 3.0299 | 51.29% | 2.82× | 5.78× | None |
| 713 | direct | 0.283 s | 5.7049 | 0.114 s | 2.8110 | 3.0328 | 50.87% | 8.45× | 17.34× | None |
| 714 | context | 0.318 s | 5.6933 | 0.343 s | 2.8075 | 3.0308 | 51.18% | 2.91× | 7.00× | None |
| 714 | direct | 0.318 s | 5.6933 | 0.132 s | 2.8110 | 3.0328 | 50.87% | 7.56× | 18.16× | None |
| 721 | context | 0.287 s | 5.7339 | 0.420 s | 3.5360 | 3.1512 | 48.02% | 2.53× | 4.12× | None |
| 721 | direct | 0.287 s | 5.7339 | 0.170 s | 3.5324 | 3.1512 | 47.97% | 6.25× | 10.17× | None |
| 722 | context | 0.304 s | 5.7472 | 0.436 s | 3.5362 | 3.1524 | 47.98% | 2.58× | 3.61× | None |
| 722 | direct | 0.304 s | 5.7472 | 0.112 s | 3.5324 | 3.1512 | 47.97% | 10.09× | 14.11× | None |
| 723 | context | 0.290 s | 5.6896 | 0.337 s | 3.5367 | 3.1521 | 47.96% | 2.80× | 5.25× | None |
| 723 | direct | 0.290 s | 5.6896 | 0.146 s | 3.5324 | 3.1512 | 47.97% | 6.47× | 12.15× | None |
| 724 | context | 0.292 s | 5.7464 | 0.383 s | 3.5348 | 3.1513 | 47.82% | 2.56× | 4.11× | None |
| 724 | direct | 0.292 s | 5.7464 | 0.114 s | 3.5324 | 3.1512 | 47.97% | 8.62× | 13.85× | None |
