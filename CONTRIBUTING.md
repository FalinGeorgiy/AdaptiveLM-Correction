# Contributing to AdaptiveLM-Correction

The most useful additions are reproductions on new hardware, independent corpora, simpler controls and improvements that reduce time to a fixed validation target. A well-documented negative result is welcome.

## Development

Use Python 3.12 and the packages pinned in [requirements.txt](requirements.txt) on Apple silicon. The GitHub workflow runs the test suite with the Linux CPU build of MLX. Rebuilding the reports requires only Python 3.10 or later.

```sh
python -m unittest discover -v
python verify_reports.py
```

The checksum manifest covers tracked files except itself. After changing files, stage any new sources and regenerate the manifest before committing. Inspect the diff, including the report output.

```sh
python verify_reports.py --update-checksums
git add SHA256SUMS
git diff --cached --check
```

Historical results describe particular revisions. Keep their logs and measurements intact. If a change affects a recorded implementation, retain a way to reproduce the original experiment. Use a fresh output directory under `reproduction/` for your own runs.

## Reporting experiments

- Document your target, controls and exclusions before measuring. Separate exploratory tuning from the paired comparison.
- Use matching seeds, training inputs, evaluation windows and batch order. Include all preparation work specific to your method in its elapsed time and synchronize the training device.
- Record hardware, software versions, power conditions, known concurrent load and all trial outcomes. Report missed targets explicitly.
- Separate throughput from time to quality. Include final test BPB and accuracy, as well as comparison with inexpensive non-neural baselines if relevant.
- Share scripts, permitted data sources and hashes. Keep private code, training files, credentials, generated weights and local paths out of pull requests.

The [count protocol](count_protocol.md) and [per-seed report](counts/README.md) illustrate the current evaluation approach.
