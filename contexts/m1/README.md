# Three-byte initialization on Apple M1

Each network has 1,268,736 parameters. See the [environment, orders and input hashes](manifest.json), [timing records](runs/) and [table scores](controls.json).

## Time and quality

Times are medians, including validation. Quality columns are means. Lower bits per byte (BPB) and higher next-byte accuracy are better. The table uses the smoothed probabilities directly. We did not time it.

| Split | Mode | Updates | Total | Weight construction | Best valid BPB | Test BPB | Test accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| A | full | 96 | 21.674 s | 0.000 s | 3.7059 | 3.8687 | 33.29% |
| A | count | 32 | 8.159 s | 0.180 s | 3.0676 | 3.2752 | 46.59% |
| A | context | 8 | 2.358 s | 0.338 s | 2.8074 | 3.0302 | 51.25% |
| A | direct | 0 | 0.490 s | 0.291 s | 2.8110 | 3.0328 | 50.85% |
| A | table | 0 | — | — | — | 3.0242 | 51.29% |
| B | full | 96 | 22.248 s | 0.000 s | 4.1552 | 3.9310 | 31.42% |
| B | count | 32 | 7.170 s | 0.143 s | 3.8496 | 3.4365 | 42.66% |
| B | context | 8 | 1.834 s | 0.169 s | 3.5359 | 3.1518 | 47.94% |
| B | direct | 0 | 0.466 s | 0.218 s | 3.5324 | 3.1512 | 47.97% |
| B | table | 0 | — | — | — | 3.1419 | 48.30% |

## Paired comparisons

A win requires less time, final validation BPB no higher than the reference's best and no regression in either test metric. Full gets its first validation time within 0.03 BPB of its own best. Count uses its full four epochs. Each ratio divides reference time by candidate time before taking the median.

| Split | Candidate | Reference | Wins | Median paired ratio |
|---|---|---|---:|---:|
| A | context | count | 4/4 | 3.65× |
| A | context | full | 4/4 | 8.13× |
| A | direct | count | 4/4 | 16.93× |
| A | direct | full | 4/4 | 34.39× |
| B | context | count | 4/4 | 4.01× |
| B | context | full | 4/4 | 9.16× |
| B | direct | count | 4/4 | 16.58× |
| B | direct | full | 4/4 | 38.07× |

## Individual pairs

The first two measurements show the random baseline after exactly eight updates. Each candidate uses eight updates or zero for direct. A failed check is listed with its reference.

| Seed | Candidate | Full at 8 steps | Full valid BPB at 8 | Candidate time | Valid BPB | Test BPB | Test accuracy | vs. count | vs. full | Failed checks |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 711 | context | 0.742 s | 5.6764 | 1.231 s | 2.8074 | 3.0310 | 51.19% | 3.20× | 6.77× | None |
| 711 | direct | 0.742 s | 5.6764 | 0.313 s | 2.8110 | 3.0328 | 50.85% | 12.58× | 26.61× | None |
| 712 | context | 2.857 s | 5.7032 | 2.879 s | 2.8069 | 3.0289 | 51.34% | 4.38× | 9.50× | None |
| 712 | direct | 2.857 s | 5.7032 | 0.674 s | 2.8110 | 3.0328 | 50.85% | 18.71× | 40.56× | None |
| 713 | context | 1.946 s | 5.7049 | 3.188 s | 2.8079 | 3.0299 | 51.29% | 2.75× | 5.07× | None |
| 713 | direct | 1.946 s | 5.7049 | 0.572 s | 2.8110 | 3.0328 | 50.85% | 15.34× | 28.22× | None |
| 714 | context | 1.717 s | 5.6933 | 1.837 s | 2.8075 | 3.0308 | 51.18% | 4.10× | 10.00× | None |
| 714 | direct | 1.717 s | 5.6933 | 0.407 s | 2.8110 | 3.0328 | 50.85% | 18.51× | 45.12× | None |
| 721 | context | 1.255 s | 5.7339 | 1.004 s | 3.5360 | 3.1512 | 48.02% | 3.99× | 11.19× | None |
| 721 | direct | 1.255 s | 5.7339 | 0.223 s | 3.5324 | 3.1512 | 47.97% | 17.94× | 50.32× | None |
| 722 | context | 2.298 s | 5.7471 | 1.775 s | 3.5362 | 3.1524 | 47.98% | 4.03× | 11.85× | None |
| 722 | direct | 2.298 s | 5.7471 | 0.470 s | 3.5324 | 3.1512 | 47.97% | 15.22× | 44.74× | None |
| 723 | context | 1.554 s | 5.6896 | 2.038 s | 3.5367 | 3.1521 | 47.96% | 4.20× | 7.12× | None |
| 723 | direct | 1.554 s | 5.6896 | 0.462 s | 3.5324 | 3.1512 | 47.97% | 18.53× | 31.40× | None |
| 724 | context | 1.641 s | 5.7464 | 1.892 s | 3.5348 | 3.1513 | 47.82% | 3.79× | 6.66× | None |
| 724 | direct | 1.641 s | 5.7464 | 0.491 s | 3.5324 | 3.1512 | 47.97% | 14.62× | 25.66× | None |
