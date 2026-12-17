# Does a new block need its own learning-rate clock?

After the initial growth pair, study whether old global schedules starve newly enabled layers. This exploratory comparison keeps the threshold, end-of-pass rule, seed, public input hashes, AdamW coefficients and time accounting unchanged. Use time to a verified full checkpoint and endpoint BPB and accuracy. Report every miss. The aim is to maximize measured savings subject to quality constraints, without requiring a twofold gain.

1. Renew. Repeat the staged schedule exactly (four through 2,048, six through 3,072, eight through 4,096, twelve thereafter). Each new group gets 128 local warm-up steps to 0.003 followed by cosine decay to 0.0003 over its remaining budget. The base layers keep the global schedule and optimizer state. Compare with the prior staged run. Parameter grouping may also change optimizer overhead.
2. Early. Activate twelve after step 512, the last check before the fixed full model led through the end at matched steps. Use the same local warm-up and decay rule. This is a new candidate selected from development observations. It changes both timing and the upper schedule versus the old late arm, so it cannot isolate either effect.

Both variants share a new allocation and run sequentially. Check starting hashes and prefix scores versus earlier controls. No test access. An apparent improvement on this seed must be reproduced against equally optimized baselines on fresh seeds in balanced order.

```sh
python -Bu small_train.py --local-rates --data data/small --download --out reproduction/small-05
```
