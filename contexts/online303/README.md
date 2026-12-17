# Interrupted 303M trial

**No paired result.** Google Colab declined a GPU reconnect due to usage limits and reported zero active sessions. The last visible output was update 3,328 in the first arm, training all 24 blocks. The actual last update on the server is unknown.

The [console excerpt](console.txt) transcribes the rounded output from the notebook. Its first row records the GPU, size, seed, planned order and training-stream SHA-256. Remaining rows contain arm, step, active blocks on the preceding update, signal BPB, watch BPB and cumulative fit seconds. At step zero only the first four blocks have nonzero residual projections. All 24 participate in training from the first update.

| Item | Observed or planned value |
|---|---|
| Implementation | [1945ede](https://github.com/FalinGeorgiy/AdaptiveLM-Correction/tree/1945ede39b098473e7fc14e7caa5f6fba33e94b1) |
| Planned shape | 24 blocks, width 1,024, 302,868,480 parameters |
| Last observed progress | 3,328 / 8,192 updates, 3,407,872 training targets |
| Last visible watch BPB | 1.96755 at 782.7 fit seconds |
| Remaining arms | No recovered four-block or automatic measurements |
| Test, peak memory, verified reload and total time | Unavailable |

The training-stream hash matches the [completed 114M trial](../online114/manifest.json). No complete manifest, checkpoint or machine-readable run was recovered for 303M. The excerpt is excluded from all endpoint, crossover and speed estimates. Do not splice a new timing onto the partial run.

To rerun the [original protocol](../../auto_protocol.md) from scratch, follow the [private Colab setup](../../BENCHMARKS.md#private-colab-setup), set RUN_114M to False and RUN_303M to True in [online.ipynb](../../online.ipynb). The model files need about 3.7 GB of temporary storage. A continuous runtime is required for this version. The separate [restartable quality trial](../../BENCHMARKS.md#resume-a-quality-run-after-a-disconnect) can checkpoint a fresh study on persistent storage, without producing comparable timings.
