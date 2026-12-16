# AdaptiveLM-Correction | Research audit

**Decision.** Progressive growth reduces time to eight updates on this workload. The claim that it preserves quality against a calibrated full-width baseline **failed**. In the follow-up, growth also lost to staying compact on mean time, memory, validation loss, test loss and accuracy. We have no evidence of a reduction in full pretraining cost at matched quality.

[Raw replication](../contexts/replication/runs/) · [Frozen design](../replication.md) · [Analysis code](../research.py) · [All comparisons](comparisons.csv) · [Confidence intervals](intervals.csv) · [Experimental guide](../BENCHMARKS.md)

## 1. Strongest test

We froze the [replication design and seed draw](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/commit/7a68462ba63489d64e3f9827db3ca69cfcd83a8d) after inspecting the original three splits and before collecting ten new C blocks. The unit is a seed block of paired runs on fixed files. Each arm saw the same shuffled batches. The two main treatments ran in random balanced order. Compact always ran last. This is a within-session replication by the project, with no external lab or new corpus.

| Eight updates on C, T4 | Mean s | Valid BPB | Test BPB | Test accuracy | Mean MLX peak GiB | Estimated products TFLOP |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated wide | 11.5325 | 3.31387 | 3.07789 | 50.1440% | 7.2511 | 26.265 |
| Grow at fixed rate | 4.2117 | 3.32094 | 3.08095 | 50.0403% | 7.2511 | 6.033 |
| Compact at fixed rate | 0.4317 | 3.31634 | 3.07920 | 50.2350% | 0.6721 | 0.312 |

| Growth versus calibrated wide | Estimate | Paired 95% t interval | Paired 95% bootstrap | Favorable signs |
|---|---:|---:|---:|---:|
| Time ratio, geometric | 2.7393× | 2.5913–2.8958 | 2.6150–2.8656 | 10/10 |
| Validation BPB difference | +0.007075 | +0.003216 to +0.010935 | +0.003929 to +0.010216 | 1/10 |
| Test BPB difference | +0.003062 | +0.001321 to +0.004803 | +0.001565 to +0.004424 | 1/10 |
| Test accuracy difference, pp | −0.10376 | −0.42737 to +0.21985 | −0.36133 to +0.16846 | 4/10 |
| Seconds saved | 7.3207 | 6.8423–7.7992 | 6.9425–7.7277 | 10/10 |

The primary quality criterion required the **upper** validation endpoint to be at most zero. Even the lower endpoint was positive. The corresponding change in validation perplexity is 2^0.007075 − 1 ≈ +0.492%. It is small, yet fails a zero-degradation rule. A tolerance chosen now would be post hoc. Accuracy alone is inconclusive. The strict joint win count was **0/10**. In the original study, neither growth recipe passed the joint gate in any of six pairs against calibrated wide. The reference itself was slower.

![Separate validation plots over time, estimated work and sample size](quality.svg)

### Calculation and inference

For a fixed split and seed, let A be final correct predictions divided by scored targets, L = −Σ log₂ p(y|x) / T and t be elapsed fit seconds. Define candidate minus reference for quality and reference minus candidate for savings. Then

- Δpp = 100(Ac − Ar), relative accuracy = 100(Ac / Ar − 1), ΔBPB = Lc − Lr, relative BPB = 100 ΔBPB / Lr.
- S = tr / tc, saved fraction = 1 − 1/S. The paired geometric mean exp(mean(log S)) estimates a multiplicative effect. Historical studies also report median ratios. A ratio of means is a third quantity.
- For seed 4072710, 10.298463 / 3.864992 = 2.66455×. The saving is 6.43347 s or 62.47%. Accuracy falls from 50.34180% to 49.63989%, giving −0.70190 pp or −1.3943% relative. Test BPB changes by 3.082663 − 3.076770 = +0.005893. Averaging the ten individual relative accuracy changes gives −0.2044%.
- Paired dispersion uses s² = Σ(di − mean(d))² / (n − 1). The interval is mean(d) ± t(0.975,n−1) s/√n. On C the validation SD is 0.0053954. Hence 0.0070752 ± 2.262157 × 0.0053954 / √10 = [0.003216, 0.010935]. The log-time SD is 0.07764. Exponentiate both log-scale endpoints. Times on neighboring runs can share thermal or load effects, so these intervals are conditional model-based summaries.
- The percentile bootstrap resamples **paired blocks** with replacement. It enumerates all n^n ordered draws for n ≤ 4 when n > 1, otherwise uses 20,000 draws for n = 10 with seed 137 and nearest-rank quantiles. n = 1 has no interval. At n = 2 a percentile interval contains only the observed range and the t multiplier is 12.706. Intervals for n ≤ 4 are sensitivity diagnostics, unsuitable for declaring reliable effects. A zero variance in deterministic outputs contains no information about new files.
- Under the sharp null of zero timing effect with no carryover, fix the two period times within each block. Enumerate the C(10,5) = 252 equally likely grow-first subsets, flipping each log ratio according to the hypothetical assignment. Two assignments are at least as extreme in absolute mean as observed, giving two-sided p = 2/252 = 0.00794. This tests the timing contrast only. The validation sign test under independent equiprobable signs gives 2(1 + 10)/1024 = 0.02148 for nine of ten losses. It tests direction, distinct from a test of the mean. The prespecified conjunction failed. Secondary endpoints, plots and multiple historical contrasts are exploratory, without multiplicity-adjusted discoveries.
- Growth first versus later gives 2.7991× versus 2.6808×. The validation contrasts are +0.00796 versus +0.00620. Dropping each block in turn leaves ratios 2.708–2.773 and validation differences +0.00624 to +0.00789. These [sensitivity results](sensitivity.csv) limit single-seed explanations. The design has no power to isolate day, device, cache and order effects. A and B share projects. C reuses exactly the same files across the two studies.

## 2. Inventory and reconstruction

All byte models use pre-norm causal attention, four heads, GELU, learned positions, 4d intermediate width, an untied 256-way head and no dropout. The exact count is L(12d² + 9d) + 642d including embeddings, biases and normalization. Compact is (d,L) = (128,6), 1,268,736 parameters. Wide is (768,16), 113,849,856 parameters. Sampling did not log its count, so it is derived from the architecture. All timed byte arms use MLX 0.32.5. See [model](../model.py), [training loop](../train.py) and [dense loop](../count_train.py).

A and B use separate files of Lua 5.4.7 and fmt 11.1.4. C uses zlib 1.3.1 and GoogleTest 1.15.2. Each partition is equally balanced across the two projects. A split has 256/96/128 distinct train/validation/test windows of 129 bytes, giving 32,768/12,288/16,384 targets. Each row resets history. One dense epoch takes eight batches of 32. The [file list](../corpus.py), [B selection](../samples.py), [C selection](../generalization.py) and [hashes](../contexts/growth/manifest.json) specify the inputs. Exact-window exclusion leaves shorter shared fragments and common project style. No test score enters an optimizer update.

| Series and manifest | Device | Logged fits | Schedule, seeds and intervention |
|---|---|---:|---|
| [Cache](../results/manifest.json) | M1 | 30 | 611–613, 621–623. Compact random. Full, adaptive cache, combined and unscaled 12 epochs/96 steps. Short 10/80. |
| [Delay](../delayed/manifest.json) | M1 | 18 | 614–616, 624–626. Full versus combined after 3 or 6 epochs, 12/96. |
| [Sampling](../sampling/manifest.json) | M1 | 18 | 631–633, 641–643. Random full versus uniform and balanced, 12/96. After epoch 3 the latter process 24/32 rows. |
| [Two-byte](../counts/manifest.json) and [reverse](../counts/repeat/manifest.json) | M1 | 16 + 4 | 671–674, 681–684. Compact full 12/96, count 4/32. The repeats reuse 674 and 684. |
| [Compact](../contexts/m1/manifest.json) and [device repeat](../contexts/t4/manifest.json) | M1 and T4 | 32 + 32 | 711–714, 721–724. Full 12/96, count 4/32, context 1/8, direct 0/0. Same seeds across devices. |
| [Wide pilot](../contexts/wide/manifest.json) | T4 | 4 | 731, 741. Random wide 12/96 at 3e−4 versus statistical wide 1/8 at 2e−6. |
| [Factorial](../contexts/optimizers/manifest.json) | T4 | 16 | 751–752, 761–762. Four wide arms at 1/8. |
| [Growth](../contexts/growth/manifest.json) | T4 | 24 | 791–792, 801–802, 811–812. Wide or 7+1, fixed or calibrated, 1/8. |
| [Replication](../contexts/replication/manifest.json) | T4 | 30 | Ten [drawn seeds](../replication.py), each with wide-auto, grow and context at 1/8. |

The 224 fits include zero-update constructions and repeat timings. Their summed measured intervals are 0.23952 T4-hours and 0.51112 M1 device-hours. These exclude diagnostics, setup outside each timer, failures, idle time and I/O. M1 uses unified memory. Hardware utilization, energy, allocator-external VRAM, CPU RSS, clock frequency, power, actual charges, hardware FLOP counters and complete checkpoint histories are unavailable. We did not independently reload absent weights. Recorded reload checks apply to count, compact, wide, optimizer and original growth suites. The replication deliberately skips saving. The cache suite [verified](../results/verified.json) the first two blocks separately.

**Timing.** Cache, delay and sampling start after constructing model and optimizer. Count and later dense suites include model creation, initial hashing, statistical construction, updates and validation. The factorial adds a second initial hash. Growth allocates and hashes a wide model even before compact training. All exclude final test and checkpoint I/O. Warm-ups differ. MLX peaks reflect allocator tracking, not total system use. Comparing timings across studies confounds these boundaries and machine load.

**Other evidence.** The [development ledger](development.csv) transcribes 133 available validation checkpoints from partial pilot logs, including 531–532 cache experiments, 660 count trials and 700 context trials. The underlying compact scripts use AdamW and A or B. Log digests identify the extracts. A digest alone cannot reconstruct an unversioned implementation. These records have no held-out test result, often no device or peak and sometimes only construction time. Absent values stay blank. CLI smoke tests, warm-ups and training-only probes are excluded from inference. The README smoke check on different windows gave 2.35× and 2/2 passes with seeds 991–992. It has no archived full manifest or independent project.

### Data dictionary

- [Runs](runs.csv) gives every seed, arm, order, device, source revision, configuration, target count, peak, rate and quality. The compact_steps field counts pre-switch steps only. The rates of auto arms are inferred peaks, before cosine decay. [Checkpoints](checkpoints.csv) contains all 1,324 logged epoch records including epoch zero and cumulative costs.
- [Arms](arms.csv) gives 73 study/split/arm means, sample variances, median times, validation hits and three Pareto flags. [Mean contrasts](comparisons.csv) contains all 95 within-study/split comparisons. [Pairs](paired.csv) gives 294 within-seed contrasts with explicit orientation. [Intervals](intervals.csv) gives 950 contrast summaries including sign counts and order sensitivity. SD uses log scale for speed. Blank cells mean unavailable, undefined or inapplicable. For speed a positive sign means log S > 0.
- [Controls](controls.csv) compares 74 arm means against available untimed references. The extra C references are reused from the growth study. [Interactions](interactions.csv) contains per-seed differences of differences. [Frozen transfer](transfer.csv) compares only weights actually scored within the same phase. [First steps](first_step.csv) gives validation accuracy as a fraction and preserves separate diagnostic times. All other accuracy fields marked pct use percent.
- [Gradient checks](gradients.csv) and [batch omissions](omissions.csv) are repeated measures at shared states. [Sample-size draws](sample_size.csv), [summaries](sizes.csv) and [scenarios](scaling.csv) have their own units. No sample count in this ledger represents 16,384 independent trials.

## 3. What accounts for performance?

### Cache correction and sampling

The name AdaptiveLM-Correction covers several interventions. The original [correction](../correction.py) uses a byte-conditioned estimate of fresh-minus-cached activation, a clipped projection of parameter displacement and an approximate backward contribution. In the [same-state audit](../results/audit/) the median relative gradient error ‖ĝ − g‖₂/‖g‖₂ fell from 1.0078 to 0.5834 and cosine rose from 0.6545 to 0.8291 across 36 snapshots. The same seeds and states recur. These statistics describe the mechanism, with no independent timing evidence. On A the combined arm hit the reference threshold in **0/3** runs, on B in 3/3. Delaying partial updates improved A hits from 1/3 to 3/3 in a new series, with median 18.09 s versus full 16.33 s.

Balanced sampling chooses a partition before dropping one of four groups uniformly. Every row has inclusion probability 3/4, so E[Σ retained gradients / 24] = (3/4)Σgᵢ/24 = Σgᵢ/32. This identity applies before clipping and AdamW. It does not imply zero bias after the nonlinear update. Median first-hit times were 18.48 versus 12.59 s on A and 8.60 versus 10.44 s on B. Neither intervention passed a two-split acceleration requirement.

### Initialization as estimation

The [count baseline](../count_init.py) fits one- and two-byte suffixes with 424 selected pairs. The [new initializer](../context_init.py) uses 87 frequent input bytes plus an escape class and produces distributions over 256 bytes. For context c and suffix s, it estimates

    q(y|c) = [n(c,y) + a q(y|s)] / [n(c) + a]
    gain(c) = sum_y n(c,y) log{ [n(c,y) − 1 + a q(y|s)] / [(n(c) − 1 + a) q(y|s)] }

Strengths are 32, 12 and 8 for one-, two- and three-byte contexts. Pair and triple gains hold the parent estimate fixed. The held-out occurrence is still present in the parent and in feature selection, so this is a ranking heuristic. It is not unbiased cross-validation. Six feed-forward layers provide 3,072 slots, allocated as 88 + 936 + 2,048. Row-centered log probabilities Z are projected onto the top 87 eigenvectors V of ZᵀZ. The best unweighted squared reconstruction error is Σ beyond rank 87 of σᵢ². This objective differs from expected language-model cross-entropy, which weights rows by usage and logits by probability. A null output coordinate normalizes state length. Soft attention and GELU introduce further approximation.

The network inherits a strong short-context estimator. On T4, [zero gradient steps](../contexts/t4/README.md) already give 3.0328/3.1512 test BPB on A/B. Eight compact updates reach 3.0302/3.1518. The direct table gives **3.0242/3.1419**, beating both on loss. One epoch did help relative to four epochs of two-byte training, by 2.87× and 2.57× median time at higher accuracy. That contrast changes the prior, rate, schedule and steps simultaneously. It cannot isolate initialization or prove learning beyond a lookup table. A direct fit still scans all training data even with zero gradient targets.

### Data volume intervention

[Recomputed on validation only](../sample_size.py) with the same verified windows, ten nested random subsets balanced by project at each smaller size, seeds 900–909. Each complete split is fitted once. Values are mean table BPB ± sample SD across draws.

| Windows | Targets | A | B | C |
|---:|---:|---:|---:|---:|
| 32 | 4,096 | 3.620 ± .094 | 3.971 ± .058 | 3.913 ± .075 |
| 64 | 8,192 | 3.308 ± .086 | 3.792 ± .045 | 3.691 ± .028 |
| 128 | 16,384 | 3.019 ± .063 | 3.638 ± .029 | 3.482 ± .030 |
| 256 | 32,768 | 2.802 | 3.527 | 3.319 |

The last doubling reduces BPB by 0.217, 0.111 and 0.164. At 32 windows, 1,517–1,556 of the 2,048 selected triple slots on average refer to unobserved contexts. Zero-gain absent keys can outrank negative-gain observed keys. They back off to parents, consuming capacity and influencing the unweighted projection. At 256 windows the rank-87 approximation alone changes validation BPB by +0.00893, +0.00554 and −0.00017. These magnitudes motivate a weighted projection. Subsets overlap substantially. This measures sensitivity of the estimator, with no neural scaling law or independent test of generalization.

### Same architecture, two initializations and two optimizers

All [16 trials](../contexts/optimizers/README.md) used 113,849,856 parameters and eight updates. Each cell below gives mean test BPB, accuracy and seconds over two seeds. Start and ordered batch hashes match within each intended comparison. AdamW uses peak 3e−4 with bias correction, weight decay .01, global clipping at one and cosine decay to 10% without warm-up. The hybrid applies MLX Muon to 96 hidden matrices, peak .006 before aspect scaling, momentum .95, Nesterov and five Newton–Schulz iterations with zero decay on these matrices. AdamW updates the rest. The optimizer factor thus includes changes in rate and decay.

| Recipe | A | B |
|---|---|---|
| Random + AdamW | 6.0544 / 10.17% / 12.32 | 6.1762 / 5.28% / 12.62 |
| Statistical + AdamW | 29.1009 / 4.01% / 11.86 | 30.5300 / 4.69% / 12.66 |
| Random + Muon hybrid | 5.4640 / 16.22% / 18.54 | 5.3876 / 16.52% / 19.14 |
| Statistical + Muon hybrid | 5.2540 / 47.01% / 17.80 | 5.3463 / 44.75% / 18.73 |

With m denoting hybrid and a AdamW, the interaction is (Ystat,m − Yrandom,m) − (Ystat,a − Yrandom,a). A gives (5.2540 − 5.4640) − (29.1009 − 6.0544) = **−23.2565 BPB** and +36.96 pp. B gives −24.3952 BPB and +28.81 pp. The large interaction is driven mainly by the damaged statistical AdamW arm. With Muon alone, statistical initialization improves test loss by 0.2100 and 0.0413 BPB. On B its validation loss rises from 5.4355 to 5.8406. A top-1 prediction can stay correct while probability assigned to rare true targets collapses. These trials cannot rank optimally tuned optimizers.

### First-update intervention

A [separate T4 diagnostic](../first_step.py) reproduced all 16 starting hashes and batch orders plus four matched small-rate runs. Using the same gradient and initial parameters θ, form θ + Δhidden + Δrest. Evaluate the original, both changes together, hidden changes alone and remaining changes alone, restoring the complementary tensors each time. This is a one-step intervention on validation, not a re-optimization. No test was scored. The [20 logs](../contexts/first_step/runs/) cover 140.85 seconds including the extra evaluations.

| Statistical start | Initial | Both | Only 96 matrices | Only remaining tensors |
|---|---:|---:|---:|---:|
| A, AdamW 3e−4 | 2.8110 | 49.3279 | 49.4507 | 2.8445 |
| B, AdamW 3e−4 | 3.5324 | 36.0014 | 36.0448 | 3.5879 |
| A, AdamW 2e−6 | 2.8110 | 3.0220 | 3.0207 | 2.8109 |
| B, AdamW 2e−6 | 3.5324 | 3.7331 | 3.7319 | 3.5325 |
| A, hybrid | 2.8110 | 9.3582 | 8.8336 | 2.8445 |
| B, hybrid | 3.5324 | 9.4850 | 9.0116 | 3.5879 |

**Interpretation.** Hidden changes alone suffice to reproduce the large initial loss. Reducing AdamW's rate by 150× sharply reduces the damage on the same weights. Even Muon disturbs the starting function. Bias-corrected AdamW initially moves each coordinate approximately by −η g/(|g|+ε) − ηλθ. Global clipping can leave the normalized direction almost unchanged. A dense perturbation to many repeated or near-zero coordinates can create a large output change. Muon changes the singular spectrum of updates. This is a plausible explanation. Which projection, head or layer drives it remains unidentified. The next intervention should separate Q, K, V, output, MLP input and MLP output and report layerwise changes in logits and gradient norms.

### Growth map and a constraint on learning

Write R for vertical replication by r = 6 and P = Rᵀ/r. PR = I. With replicated affine parameters and the same epsilon, LayerNorm(Rx) = R LayerNorm(x) since mean and variance are unchanged. Read each old projection through P. Scale Q and K by r^(1/4) each so their dot product changes by √r, canceled by the enlarged head denominator. Extra queries start at zero and extra values feed zero output columns. The feed-forward output writes through R. Extra residual blocks start at identity. Induction over pre-norm blocks and the final readout WP proves preservation of logits in exact arithmetic for this architecture. The largest observed absolute discrepancy on the two checked training rows per switch was 1.13e−4. This is a limited numerical check.

For a new residual term B φ(Ax) with B = 0, the first data gradient with respect to A is Bᵀ times the upstream derivative followed by the activation derivative and xᵀ, hence zero. B can move. Weight decay can still change A. **Only one large update occurs.** New blocks cannot use a second data gradient to adapt these input features. Nonzero output weights do not demonstrate useful depth. Growth resets Adam moments, changes the wide random spare channels relative to the compact network, and applies the last cosine factor 0.1. In fixed growth the first wide rate is 2e−7. Eight full-width steps begin at 2e−6. Equal peak does not imply equal effective optimization.

For a trial direction u, forward KL between pre-step and perturbed outputs is approximately η² uᵀFu/2. Using trial 1e−5 and target 5e−5 nats, the code estimates η = clip(1e−5 √(5e−5/max(KL,1e−12)), 1e−8, 3e−4). Rescaling the first displacement reuses Adam's moments. The trial uses training rows, and subsequent directions, curvature and actual achieved KL are unobserved. Replication wide-auto peaks ranged from 2.86e−8 to 5.67e−8. The original growth-minus-wide test change averaged −0.05498 BPB. Calibrating wide alone changed its loss by −0.05531. Against this calibrated arm the mean difference became +0.00033. In the full two-by-two design (grow-auto − wide-auto) − (grow − wide) was +0.03767/+0.06825/+0.06348 BPB on A/B/C. Rate choice explains much of the apparent advantage. The follow-up contrasts two complete recipes, so it cannot identify a pure architectural effect.

### Frozen transfer

The [frozen study](../contexts/transfer.md) uses Qwen2.5-Coder-1.5B, 1,543,714,304 parameters, FP16 on T4, zero training steps, original tokenizer and a separate inference table of 2,314/2,772 contexts. No optimizer or randomized replicate. A maximum mix of 0.20 was selected on pooled validation. Accuracy rises by 43/5,377 = 0.800 pp and 21/5,107 = 0.411 pp. Bits per **token** decrease by 0.1005 and 0.0692. One A training window was excluded during UTF-8 conversion. Timing, peak memory and exact original pretraining overlap are unknown. This evidence cannot support claims for training a billion-parameter model.

## 4. Cost and scaling

### Fixed budget, time to target and Pareto fronts

For target q define τ(q) as the **first recorded** elapsed time with validation BPB ≤ q. Earlier baseline studies use each block's minimum full validation BPB + 0.03. This retrospective threshold is convenient for reconstruction and favors a complete baseline trajectory. Crossing times between checkpoints are unknown. Missing hits are right-censored. A ratio is supplied only if both hit. Never ignore failed runs when interpreting a conditional median. The CSV strict column compares **final** scores, whereas the older study-specific gates sometimes use best baseline validation and earlier reference time. Keep their [original definitions](../context_protocol.md).

- Compact T4, median paired first-hit ratio versus full on A/B is 5.62×/4.12× for context, 5.93×/4.15× for count and 16.94×/13.01× for direct. Direct is scored immediately after fitting the prior. It reaches an easy retrospective target. No random-start step-zero measurement is available.
- The [wide pilot](../contexts/wide/README.md) headline 9.14× and 9.08× divides 102.27/11.19 and 104.05/11.45. At eight steps the random arm actually finished in 9.17 and 10.93 seconds, earlier than the statistical arm, with much worse validation scores. Different rates, warm-ups and horizons confound the effect.
- For factorial, growth and replication each arm has just one validation checkpoint. No common prospective threshold or recovery curve was measured. **Time to equivalent final quality and its cost savings are unidentified.**

A point is dominated when another arm within the same study and split is no worse on time, test BPB and test error (100 − accuracy percent), and is strictly better on at least one. Repeat with estimated model products or model plus Newton–Schulz products replacing time. [All three fronts](arms.csv) use arithmetic means, omit untimed controls and allow different final sizes. In the first growth study only grow survives the time front on A. Grow, grow-auto and wide-auto survive on B and C. In replication, compact dominates grow. If a wide checkpoint is mandatory, only grow and wide-auto qualify and each trades cost for quality. Under a zero-degradation constraint, grow is infeasible on the observed means.

For a cost C in seconds or estimated TFLOP, the descriptive quality ratio is (8 − test BPB) / C. A uniform byte model costs 8 bits per target. This score rewards a strong prior, can be negative, and does not price inference. For seed 4072710, (8 − 3.08266)/3.86499 = 1.2723 versus (8 − 3.07677)/10.29846 = 0.4781 bits saved per target per fit second. It is not a matched-quality speedup.

### Arithmetic versus hardware counters

Use two products accounting conventions. One multiply-add counts as two FLOPs. The coarse training proxy 6ND uses parameters N and gradient targets D. With Nc = 1,268,736 and N = 113,849,856, full work is 6 × 32,768 × N = **22.384 TFLOP**. Seven compact steps plus one wide give 6 × 4,096 × (7Nc + N) = **3.016 TFLOP**, a 7.42× ratio or 86.52% less. This excludes validation and optimizer work. Direct has zero gradient FLOPs and positive fitting cost.

The shape-based estimate per forward target at sequence length T is F = L(24d² + 4Td) + 512d. The terms count dense projections, full-square QK and AV, and the vocabulary head. Use 3F for forward/backward, F for validation and probes. The full model uses 110,592 forward-equivalent targets (3 × 32,768 + 12,288). Wide-auto adds 2 × 1,024 probe targets. Growth adds two 128-position switch windows at each size and validates wide. These give 25.788 TFLOP for fixed wide, 26.265 for calibrated wide and 6.033 for fixed growth. The latter saves 20.232 TFLOP versus calibrated wide, about 77.0%. The measured 2.74× is smaller than the estimated 4.35× product ratio. On cache runs the proxy scales the prefix blocks by the logged fresh fraction. Sampling uses actual selected targets. No hardware counters were collected. Triangular attention kernels, activation recomputation, count fitting, selection, cache corrections, drift probes, normalization, loss, transfers and elementwise optimizer costs can shift actual work.

For MLX Muon 0.32.5 a matrix with short side m and long side n uses approximately 4m²n + 2m³ products in FLOP units per Newton–Schulz iteration (XXᵀ, A², BX). Four d×d and two d×4d matrices per layer give 60d³. Thus 8 × 16 × 5 × 60 × 768³ = **17.395 TFLOP** extra. The resulting estimated 43.182 versus 25.788 TFLOP ratio of 1.67 is consistent in direction with ~1.5× wall time. The hybrid recorded a lower MLX peak, about 6.83 versus 7.25 GiB.

The replication saves (11.53249 − 4.21175)/3,600 = **0.002034 T4-hours per short fit**, or 0.02034 over the ten pairs. At a hypothetical $2 per device-hour this is $0.00407 per fit. Growth saves about 8 KiB in mean tracked peak versus calibrated wide, practically zero. Keeping the compact model gives a 0.672 GiB mean peak but changes the deliverable. These are timer-based illustrations. No billing data were logged.

### Falsifiable scale hypotheses

There is one directly tested final growth size and one tiny training budget. Fitting a power law for speed or quality would be underidentified. The [scenario calculator](scaling.csv) uses nominal dense sizes. Only the 113,849,856 row uses an observed final architecture. For the long-run illustration assume 20N targets, constant effective 100 TFLOP/s at either size, no communication, no extra convergence steps and no overlap or switching overhead. These are explicit assumptions inspired by the separation of data and parameter budgets in [compute-optimal training research](https://arxiv.org/abs/2203.15556). They neither characterize this T4 nor determine an optimal byte budget.

| Final N | 8-step 6ND full / grow TFLOP | Work ratio | FP32 Adam state incl. weights and gradients GiB | Long baseline EFLOP / hours | Hours saved if first 10% compact | Hypothetical saving at $2/h |
|---|---:|---:|---:|---:|---:|---:|
| 113.85M | 22.38 / 3.02 | 7.42 | 1.70 | 1.555 / 4.32 | 0.427 | $0.85 |
| 300M | 58.98 / 7.59 | 7.77 | 4.47 | 10.8 / 30 | 2.99 | $5.97 |
| 1B | 196.61 / 24.79 | 7.93 | 14.90 | 120 / 333.33 | 33.29 | $66.58 |
| 3B | 589.82 / 73.95 | 7.98 | 44.70 | 1,080 / 3,000 | 299.87 | $599.75 |

16N bytes models weights, gradients and two Adam moments in FP32 before activations, extra buffers, replicas and caches. A complete wide update retains this requirement for unsharded training. At 1B the state estimate alone is 14.90 GiB. Allocation success cannot be inferred. Architecture choices must satisfy integer replication, equal head count and compatible positions or require a different map.

Let f be the fraction of targets processed compactly, r = Nc/N, u = wide throughput in FLOP/s divided by compact throughput, h normalized switching and setup overhead, and δ additional wide targets divided by the baseline budget required to recover quality. Relative time in the proxy is

    Tgrow / Twide ≈ 1 − f(1 − r × u) + h + δ
    benefit requires h + δ < f(1 − r × u).

If r × u ≥ 1 no positive fraction helps in this model. At 114M, f = 0.10 and u = 1, just 9.89% extra wide targets erase the advantage before overhead. With h = .02 and δ = .10 the run becomes about 2.1% slower. Keeping **only seven compact steps** at 1B over 20 billion targets gives ideal savings of 28,672(1 − 0.001269)/20 billion = **0.000143%**. Any material end-to-end benefit requires a compact phase that scales with the training budget and retains utility. The current schedule of seven eighths at much longer horizons remains untested.

## 5. Limitations, novelty and research plan

### Threats that matter

1. Reusing A/B for development and inspecting C before replication makes their estimates conditional. New seeds address order and initialization only. Repeating the same seed on a second device cannot double the sample size.
2. Statistical construction sees the entire training corpus before step one. Including its time is essential. Equal gradient counts do not guarantee equal information access. The count table and direct model are mandatory baselines.
3. The four-arm study changes matrix rate, optimizer geometry and decay together. The original wide pilot also changes horizon and warm-up. Statistical AdamW is severely mistuned at the common rate. Comparing a favorable treatment with that reference exaggerates gains.
4. Mirrored orders in the first growth experiment change seed simultaneously. Between-machine noise, background activity and compilation remain uncontrolled. The four reverse-order count timings use the same seeds with different load and a different source revision. They cannot isolate order.
5. Saving and testing are outside timing. Two training windows do not certify all-input preservation in floating point. Single validation endpoints cannot identify a learning curve. Missing raw token predictions prevent project-cluster reanalysis or calibrated probability diagnostics after the fact. Byte prediction does not measure compilation, correctness or reasoning.
6. No full-size convergence study or independent external replication exists. Rebuilt summaries verify arithmetic and integrity of the supplied records. They cannot authenticate unobserved trial selection, recover a missing checkpoint or establish priority.

### Prior art

Function-preserving expansion has precedents in [Net2Net](https://arxiv.org/abs/1511.05641), [bert2BERT](https://arxiv.org/abs/2110.07143), [LEMON](https://arxiv.org/abs/2310.07999) and [masked structural growth](https://arxiv.org/abs/2305.02869). [LiGO](https://arxiv.org/abs/2303.00980) learns growth operators. [Svete and Cotterell](https://aclanthology.org/2024.naacl-long.381/) establish representability of n-gram models for particular attention mechanisms. This implementation uses approximate soft attention, finite GELU gates and a compressed output subject to a [rank bottleneck](https://arxiv.org/abs/1711.03953). The plausible contribution is a specific reproducible construction combining a suffix prior, a deterministic pre-norm transfer and a negative result on calibration. Priority for that combination remains unverified. A focused literature search cannot establish absence of earlier implementations.

### Experiments that could change the decision

1. **Optimize on validation only.** Lock fresh project-level train, tuning, confirmation and sealed test partitions, deduplicating related repositories and near-clones. Split by repository family and time where possible. Balance repeated-source, natural text and long-context tasks. Freeze preprocessing and hash all splits. Keep development data out of final claims.
2. **Factor the design.** Cross random versus statistical start, compact-only versus full-only versus growth, and AdamW versus a Muon hybrid. Add calibrated and equal-rate controls, full-width optimizer reset at the matching boundary, transferred moments versus reset, direct table, zero-update model and compact plus expansion with zero wide updates. Vary full steps after handoff (0, 1, 2, 4, 8, 32+) and measure gradient norms in newly opened branches. If zero wide updates or compact-only match, reject a benefit from new capacity at that horizon.
3. **Control rate and resources.** Use the same search budget in device-hours per cell, identical seed blocks, and log-uniform initial ranges for AdamW peak 1e−8–3e−3 and Muon matrix multiplier 1–40. Include zero and .01 matrix decay, warm-up fractions 0/.03/.10, compact fractions 0/.10/.25/.50/.875 and KL targets 1e−6–1e−3. These are proposed ranges. Use successive halving with increasing budgets, retain slow starters as sentinels, then evaluate finalists at full horizon on untouched validation projects. Optimize median time to a predeclared validation threshold subject to accuracy and stability constraints. Charge tuning, probe and failed-run costs separately and amortize explicitly.
4. **Test a prior matched to the architecture.** Replace unweighted logit projection with rank k minimizing Σc w(c) KL(qc ‖ softmax(UcVᵀ)) under slot and norm constraints. Use train-only cross-fitting to estimate gains, frequency weights and shrinkage. Enforce k ≤ d minus marker, position and norm directions. Allocate only positive-gain contexts by held-out gain per slot. Reject if a simple table or the old projection matches at equal wall time. Estimate per-group sensitivity uᵀFu and calibrate a proposed joint update against measured KL, logging the residual after calibration.
5. **MuonClip is a hypothesis.** Use AdamW on non-matrices, compare [Muon](https://arxiv.org/abs/2502.16982) on hidden matrices with and without [Kimi K2 QK-Clip](https://raw.githubusercontent.com/MoonshotAI/Kimi-K2/main/tech_report.pdf#page=3). Log per-head maxima before and after each update. For ordinary dot-product heads, scaling both Q and K by √min(1,τ/M) when maximum logit M exceeds positive τ contracts that measured score. Check exact implementation and dtypes. Clipping can damage the deliberately sharp positional heads. Test no clipping, common clipping and separate thresholds for prior heads. If damage persists with controlled QK and is eliminated by constraining MLP outputs, reject an attention-only explanation. No MuonClip result is claimed here.
6. **Statistical plan.** Randomize treatment order within paired blocks across days and devices. Use independent held-out projects as the outer sampling unit and paired seeds within project. For a planning example, using SD .005395 and target difference .002 BPB, (1.96 + .84)² × (.005395/.002)² ≈ 57.1, rounded up to 58 independent paired observations for an approximate two-sided 80% power calculation under normal noise. This is a within-C illustration. Estimate between-project variance first, inflate for clustering by 1 + (m − 1)ρ, simulate power for the joint endpoint and freeze a scientifically justified margin before confirmation. Use hierarchical resampling across projects and then seeds, Holm adjustment for multiple primary contrasts and a prespecified stopping rule. Report all censoring and restricted mean time through the common budget. Do not select only successful pairs.
7. **Scale conditionally.** Start with 114M at 100× and 1,000× the present target count using additional unique data. Compare fixed-target and fixed-product budgets. Advance to 300M, 1B and 3B only after reproducible device-hour gains at a matched threshold, across multiple corpora and with generated-program tests. Reject the general claim if the baseline catches up before break-even, if the held-out margin fails, or if gains disappear after equal tuning.

### Publication checklist

Register hypotheses, margins, power simulation and exclusion rules. Archive immutable data manifests, source revisions, environment, seed draws, checkpoints, all intervening validation curves, profiler traces and negative runs. Report separately the construction theorem, first-step causal intervention and end-to-end evidence. Obtain independent reproduction on a second stack and machine. A defensible current paper would be a small-scale empirical study of how calibrated baselines change conclusions about early Transformer growth. A general acceleration paper needs the scale and transfer gates above.

Run `python research.py --check` to rebuild derived audit tables and the figure offline. Run `python verify_reports.py` to verify repository hashes and the historical reports. The [benchmark guide](../BENCHMARKS.md) lists the separate commands for new measurements.
