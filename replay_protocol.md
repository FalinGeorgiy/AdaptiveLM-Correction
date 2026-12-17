# Fresh execution pairs and depth schedules

The 196907 pilot is exploratory and excluded from fresh estimates. Use the same width 96 model, 12 blocks, public hashes, BF16, AdamW, 6,144 updates at batch 64, and the same development split as [before](small_protocol.md). Use seeds 782903, 468701 and 953021. For each seed permute the 6,144 complete batches with NumPy default_rng(seed), preserving language balance. Verify the SHA-256 of the resulting bytes and initial weights. Keep the final test sealed.

## Full depth execution

Run eager then graph for seeds 782903 and 953021, graph then eager for 468701. Use the same graph implementation and CUDA tensor learning rate as in [the pilot](small_graph.md). Each pair shares one device allocation. Include every in-arm setup, the first eight eager steps, graph capture, validation, threshold checkpoint if reached, final write and reload. Exclude shared downloads, permutation and warm-up. Measure the pass ratio and the first verified joint target separately. Misses have no time ratio. Require matching hashes and all recorded metrics for an exact equivalence claim. Report every outcome, including failures. Use the geometric mean of paired time ratios with a 95% Student interval on log ratios as a descriptive estimate. Three pairs do not establish order invariance or generalization. Do not mix the original scalar-rate reference into the ratios.

## Controller follow-up

Use the same fresh seeds and batches. Apply graph replay across phases. Warm up at each new depth and recapture when tensors or state storage change. Preserve AdamW step counts and the global stream offset. Directly compare fixed depths, staged, late, renewed, early and signal-driven growth to the full graph baseline. Probe-guided branches need a common-state rollback and all discarded work must count. Use the previous joint thresholds and endpoint criteria. Distinguish execution savings from any benefit of layer scheduling. When no growth occurs the result is shallow. One allocation may differ from another even on the same GPU model. No paid run beyond this short series is implied.
