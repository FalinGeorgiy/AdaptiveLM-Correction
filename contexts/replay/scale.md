# Execution and delayed depth at four sizes

**One short development run per configuration.** Each compares 192 updates on 196,608 C/C++ byte predictions from the same seed and stream. A forced jump activates every block after 96 updates. No quality threshold, convergence claim or seed-level inference. The 1B row uses a byte Transformer trained from scratch.

![Early development BPB by time and training work](scale.svg)

## CUDA Graphs at the same depth schedule

| Parameters | Schedule | Eager updates s | Graph updates s | Update ratio | Eager through reload s | Graph through reload s | Reload-inclusive ratio | Matching check triples | Final SHA equal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1,399,104 | full | 4.039 | 0.885 | 4.565× | 4.345 | 1.199 | 3.622× | 4/4 | True |
| 1,399,104 | grow | 2.847 | 0.882 | 3.227× | 3.104 | 1.137 | 2.731× | 4/4 | True |
| 113,849,856 | full | 5.670 | 5.484 | 1.034× | 10.919 | 10.444 | 1.045× | 4/4 | True |
| 113,849,856 | grow | 3.662 | 3.619 | 1.012× | 8.764 | 8.695 | 1.008× | 4/4 | True |
| 302,868,480 | full | 12.643 | 12.640 | 1.000× | 26.387 | 25.475 | 1.036× | 0/4 | False |
| 302,868,480 | grow | 7.425 | 7.672 | 0.968× | 20.144 | 20.265 | 0.994× | 0/4 | False |
| 1,008,316,416 | full | 36.323 | 36.269 | 1.002× | 90.211 | 93.317 | 0.967× | 0/4 | False |
| 1,008,316,416 | grow | 21.855 | 22.206 | 0.984× | 69.834 | 64.799 | 1.078× | 0/4 | False |

Each check triple includes mean training loss over 48 updates, development BPB and accuracy. Equality refers to recorded values and the SHA-256 digest of model weights. Time ratios are eager divided by replay, so a ratio below one means replay was slower.

## Forced growth versus full depth within each backend

| Parameters | Backend | Update ratio | Through reload ratio | Δ BPB | Δ accuracy (pp) | Both scores at least as good at step 192 |
|---:|---|---:|---:|---:|---:|---|
| 1,399,104 | eager | 1.419× | 1.400× | +0.006263 | +0.049 | False |
| 1,399,104 | graph | 1.003× | 1.055× | +0.006263 | +0.049 | False |
| 113,849,856 | eager | 1.549× | 1.246× | -0.019085 | +0.403 | True |
| 113,849,856 | graph | 1.515× | 1.201× | -0.019085 | +0.403 | True |
| 302,868,480 | eager | 1.703× | 1.310× | -0.002887 | +0.635 | True |
| 302,868,480 | graph | 1.648× | 1.257× | -0.006574 | +1.404 | True |
| 1,008,316,416 | eager | 1.662× | 1.292× | +0.008841 | -0.159 | False |
| 1,008,316,416 | graph | 1.633× | 1.440× | +0.002460 | -0.635 | False |

Time ratios are full divided by growth. Score differences are growth minus full on 8,192 development predictions. Negative BPB and positive accuracy differences favor growth. A better score here only describes an early training point. A constant four-block arm, independently tuned full initialization, longer horizons and paired seeds are needed to attribute a gain to activation.

## Measurements in execution order

| Width × depth | Arm | Active at start | Est. training TFLOP | Updates s | Fit s | Through reload s | Peak GiB | Reserved GiB | Final BPB | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 × 12 | full-eager | 1,399,104 | 1.94 | 4.039 | 4.238 | 4.345 | 0.079 | 0.104 | 4.674617 | 24.146% |
| 96 × 12 | full-graph | 1,399,104 | 1.94 | 0.885 | 1.080 | 1.199 | 0.079 | 0.145 | 4.674617 | 24.146% |
| 96 × 12 | grow-graph | 507,456 | 1.30 | 0.882 | 1.032 | 1.137 | 0.079 | 0.143 | 4.680880 | 24.194% |
| 96 × 12 | grow-eager | 507,456 | 1.30 | 2.847 | 2.995 | 3.104 | 0.079 | 0.104 | 4.680880 | 24.194% |
| 768 × 16 | full-graph | 113,849,856 | 137.53 | 5.484 | 7.056 | 10.444 | 1.955 | 2.344 | 4.228399 | 25.024% |
| 768 × 16 | full-eager | 113,849,856 | 137.53 | 5.670 | 7.320 | 10.919 | 1.955 | 2.027 | 4.228399 | 25.024% |
| 768 × 16 | grow-eager | 28,832,256 | 86.05 | 3.662 | 5.315 | 8.764 | 1.955 | 2.027 | 4.209314 | 25.427% |
| 768 × 16 | grow-graph | 28,832,256 | 86.05 | 3.619 | 5.206 | 8.695 | 1.955 | 2.326 | 4.209314 | 25.427% |
| 1024 × 24 | full-eager | 302,868,480 | 363.97 | 12.643 | 16.993 | 26.387 | 5.126 | 5.156 | 4.262913 | 24.646% |
| 1024 × 24 | full-graph | 302,868,480 | 363.97 | 12.640 | 16.871 | 25.475 | 5.126 | 5.512 | 4.265576 | 23.828% |
| 1024 × 24 | grow-graph | 51,025,920 | 212.45 | 7.672 | 11.571 | 20.265 | 5.126 | 5.533 | 4.259001 | 25.232% |
| 1024 × 24 | grow-eager | 51,025,920 | 212.45 | 7.425 | 11.395 | 20.144 | 5.126 | 5.156 | 4.260026 | 25.281% |
| 2048 × 20 | full-graph | 1,008,316,416 | 1200.46 | 36.269 | 53.595 | 93.317 | 16.982 | 17.285 | 4.297782 | 25.134% |
| 2048 × 20 | full-eager | 1,008,316,416 | 1200.46 | 36.323 | 51.454 | 90.211 | 16.982 | 17.027 | 4.325669 | 24.695% |
| 2048 × 20 | grow-eager | 202,715,136 | 720.52 | 21.855 | 36.630 | 69.834 | 16.982 | 17.047 | 4.334510 | 24.536% |
| 2048 × 20 | grow-graph | 202,715,136 | 720.52 | 22.206 | 34.310 | 64.799 | 16.982 | 17.307 | 4.300243 | 24.500% |

Updates include capture, warm steps, transitions and the activation check. Fit also includes model copy, initialization fingerprint, validation and optimizer checks. Through reload adds final hashing, checkpoint I/O and rescoring. Shared startup, downloads, warm-up and CPU base construction are excluded. Peak PyTorch allocation and reservation are measured before export. Growth retains all weights and ultimately trains every block.

Dense training FLOPs use three times estimated forward work per prediction, summed at the actual depth. For width w and depth d this uses d(24w² + 4·128w) + 512w forward FLOPs. Attention is counted on the full square. This approximation excludes validation, optimizer work, activation checks and I/O.

Cold starts, filesystem timing, changes in attention kernels and host scheduling can dominate these small budgets. Backend order alternates by shape. Full depth always precedes growth. Two allocations share the same device class but may have different performance.

Service cost USD 0.102578 before promotions. [Protocol](../../replay_scale.md) · [Code](../../replay_scale.py) · [Three smaller models](scale-compact.log) · [1B](scale-large.log) · [Compact job](scale-compact.json) · [Large job](scale-large.json)
