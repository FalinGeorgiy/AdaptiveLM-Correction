# Wide model pilot

Can a three-byte start still help after one epoch of full gradient updates in a 16-block Transformer of width 768? The larger network starts from the same predictor as the compact model. It has no additional statistical information at initialization. Repeating each residual vector six times preserves LayerNorm. Input projections average those copies. Scaling both queries and keys by the fourth root of six preserves the attention temperature. The extra residual branches have zero initial output and trainable weights.

Use the same windows, optimizer, cross-entropy, batch size, logging, warm-up trials and checkpoint checks as the [compact study](context_protocol.md). Run one pair per split on the T4, in opposite orders. Seed 731 on A runs random initialization first. Seed 741 on B runs the statistical start first. Use full-precision weights, no frozen layers, no teacher and no external checkpoints.

- Random start runs 12 epochs with an eight-step warm-up and a lower peak learning rate of 0.0003 for the larger model.
- Statistical start runs one epoch at the compact recipe's peak rate of 0.000002. Its timer includes estimating the statistics and expanding the weights.
- Compare first-epoch validation BPB and time after eight updates on each side. Compare final test BPB and accuracy and charge the statistical recipe its total time against the first random epoch within 0.03 BPB of the best random validation score. Require the same strict quality conditions as in the compact study.

This is a pilot with 32,768 training targets per epoch. The schedules differ, the random baseline is not tuned, and a model this large is severely data-limited here. This measures early learning from scratch. It cannot establish a speedup for large-scale pretraining or adaptation of pretrained models.
