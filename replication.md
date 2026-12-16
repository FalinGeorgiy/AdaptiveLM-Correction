# Seed replication on the existing C files

This is a follow-up after seeing the first growth results. C has already been inspected. This design tests sensitivity to seeds and order on fixed data. It cannot provide an independent corpus or generalization estimate.

Before measuring, freeze ten new seeds drawn without replacement and a uniform subset of five of ten block positions for grow-first using Python SystemRandom. The [runner](replication.py) stores both draws. No tuning, exclusions or optional stopping. Run on one T4, warming each method once on A. Charge the same timer as in the [growth protocol](growth_protocol.md), score test afterward and omit checkpoint storage and reload for this replication. Each block contains two adjacent timed runs and a compact diagnostic in third place. All use the same ordered C training windows for eight steps.

- Compare fixed grow at peak 2e-6 to wide-auto. The reference pays for one training-only probe. The contrast changes the rate policy as well as the size schedule. Report the geometric mean of paired time ratios (wide-auto divided by grow) and two-sided exact randomization p for the sharp null of zero timing effect using mean log ratio and all 252 balanced assignments, conditional on no carryover.
- Primary quality endpoint is mean paired validation BPB difference (grow minus wide-auto). Report paired 95% Student intervals, percentile bootstrap and signs. Require an upper interval endpoint at or below zero for a claim of no validation degradation. Require a lower timing ratio bound above one and a two-sided timing p below .05 as well. This conjunction is deliberately strict. Label secondary test BPB and accuracy exploratory and retain the original per-pair strict checks.
- Compare to eight compact steps at the same fixed peak, with a different final architecture. Report its costs descriptively since order is fixed. Report order-stratified effects for the main pair. Seeds are blocks, never bytes. One session cannot identify between-machine variation. A compact result competitive with growth undermines a claim that extra capacity is already useful.

Run with a fresh output directory and access to the four public archives.

~~~sh
python replication.py --data data --download --out reproduction/replication --require-cuda
~~~
