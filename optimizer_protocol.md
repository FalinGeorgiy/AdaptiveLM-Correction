# Initialization and optimizer comparison

Run a two-by-two comparison on the same 113,849,856-parameter architecture as the [wide pilot](wide_protocol.md). The adaptive initialization is the expanded three-byte estimator. The random initialization is the standard MLX network. All layers are trainable in every arm.

- Run all four combinations for seeds 751 and 752 on A and 761 and 762 on B. Use the [balanced order](optimizer_design.py), identical batches and one epoch of eight updates in all arms. Validate both the original random weight hash and each post-initialization hash across optimizers. Check the batch order and reload all 16 checkpoints.
- Use cosine decay to 10% of peak without warm-up and clip global gradient norm to one. AdamW uses a peak of 0.0003, bias correction and decoupled weight decay 0.01. Use the same settings for AdamW in the hybrid. This deliberately replaces the earlier adaptive recipe's smaller learning rate with a common schedule.
- Use [MLX Muon](https://ml-explore.github.io/mlx/build/html/python/optimizers/_autosummary/mlx.optimizers.Muon.html) on the 96 hidden attention and feed-forward weight matrices. Set its peak to 0.006, Nesterov momentum to 0.95 and five Newton-Schulz steps. Disable Muon's coupled L2 term. AdamW handles embeddings, the output head, normalization and bias parameters.
- Charge the full cost of model setup, statistics, both starting hashes, training and validation. Warm all methods on a small training subset. Exclude checkpoint I/O and test evaluation. Report paired time ratios, test BPB and accuracy differences for each factor with the other fixed. Retain all trials. Prefer lower BPB, then higher accuracy. Report speed separately.

This is a fixed-budget sensitivity check. The rates have not been tuned per optimizer or initialization. Two seeds on each small split establish neither optimizer superiority in general nor a time-to-convergence result.
