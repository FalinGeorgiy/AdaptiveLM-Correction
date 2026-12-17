# Short execution screen across model sizes

Use one compact allocation for widths 96, 768 and 1024 with 12, 16 and 24 blocks. Separately run width 2048 with 20 blocks. The latter is a billion parameter byte model, four attention heads with head dimension 512. The attention backend can differ across shapes. A result here does not transfer directly to another architecture, tokenization or longer context.

Use one seed 782903. Take 192 shuffled complete batches of 8 windows of length 129 from the verified expanded50 training stream. All runs predict the same 196,608 bytes. Score only the first 64 signal windows (8,192 predictions) at steps 48, 96, 144 and 192. Signal composition may be narrow. The watch and test sets remain closed. No parameter tuning. Keep the 6,144 step schedule with 128 warm-up steps and peak LR 0.0003. Use StreamLM default initialization, identity after block four, fused AdamW with global step LR, BF16 autocast and norm clipping at one. This batch and recipe differ from the full small-model passes.

For every shape compare full depth to a forced jump from four to full after 96 updates. Run both with eager CUDA and CUDA Graphs on the same initial weights and stream. Verify numerical neutrality of activation on a probe, update counts, saved weight reload and rescoring. Compare final hashes and all four score and loss observations across backends within each schedule. A matched start imposes no claim of equivalence between the schedules. Alternate which backend runs first across sizes. Full runs precede growth, so cold start and order effects remain possible.

Time a disposable small warm-up outside the arms implicitly as part of the service bill. Within each arm sum four synchronized update segments including graph warm-up, capture and the switch check. Track time from model copy through validation and optimizer checks and separately through weight verification including SHA-256, save, reload and rescoring. Exclude shared data preparation, disposable warm-up and creation of the common CPU base from in-arm times. Track peak PyTorch bytes allocated and reserved before checkpointing. Report paired time ratios separately for execution and schedule. Include misses, failures and slower runs. This is a feasibility study at a fixed update count. It cannot establish time to convergence or equivalence at useful quality.

Use separate writable directories with the source on PYTHONPATH and the [depth dependencies](replay_depth.md). Each explicit invocation fetches public source archives and requires one CUDA device.

```sh
python -Bu -m replay_scale compact
python -Bu -m replay_scale large
```
