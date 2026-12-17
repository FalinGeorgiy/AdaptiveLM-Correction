# Depth run details

See the [fresh execution protocol](replay_protocol.md) for seed and input definitions.

Join on the seed, stream digest and initial state. Each allocation runs one fresh full-depth graph control plus all nine alternatives. Order starts with full, staged, automatic, late, renewed staged, early, fork, four, six, eight for the first seed. Reverse for the second and rotate by four for the third. Start timers before model setup and include all validation, controller-specific preprocessing, capture, branch probes, reload and verification. Graph capture follows eight eager updates on each new depth or restored state. Never reuse a graph after replacing optimizer buffers. Count only retained updates toward the 6,144-step stream and keep separate discarded work. The original seed is excluded.

Use the original schedules, with an independent 128-step ramp for new groups only for the two local-rate variants. Automatic uses the [two consecutive gains rule](small_switch.md). Fork uses [equal-work lookahead](small_forks.md) from its own state at 2,048, 3,072 and 4,096. Compare 64 updates against the affordable next-depth update count. Retain the winning branch with its exact optimizer and cursor. The fork uses the development signal. The other automatic policy uses the old tune data. Neither has test access. An unexpanded arm cannot earn a full-model hit. No selection using watch or test.

The fixed four, six and eight prefixes are evaluated at their own depth. Require full-depth controls to have 12 active blocks throughout and every growth hit to have reached 12. For all methods report end-of-pass BPB and accuracy, elapsed time through verified reload, and target misses. Compare each controller with full graph execution inside its own job. Do not mix the speedup of replay itself into a growth claim. No endpoint parity if BPB is higher or accuracy is lower.

Use Python, PyTorch 2.6.0 with CUDA 12.4 and NumPy 2.2.2. Run each command in a fresh writable directory with the source directory on PYTHONPATH. Replace SEED by a listed integer. Public downloads and training only take place on explicit invocation.

```sh
python -Bu -m replay_pair SEED
python -Bu -m replay_depth SEED
```
