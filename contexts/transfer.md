# Frozen code model transfer

[Qwen/Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B/tree/df3ce67c0e24480f20468b6ef2894622d69eb73b) has 1,543,714,304 parameters. We used torch.float16 on a Tesla T4. The model and tokenizer are fixed. A separate table counts training continuations of two or three tokens. It must remain available at inference.

The [predefined rule](../pretrained_protocol.md) selected a maximum mixing weight of 0.20 on pooled validation loss. The actual weight decreases with fewer observations. The zero row is the unmodified model. See [raw metrics and versions](transfer.json).

| Split | Maximum weight | Context matches | Test bits per token | Correct | Test accuracy | Extra correct |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.00 | 2125/5377 | 3.5492 | 2841 | 52.84% | +0 |
| A | 0.10 | 2125/5377 | 3.4619 | 2860 | 53.19% | +19 |
| A | 0.20 | 2125/5377 | 3.4487 | 2884 | 53.64% | +43 |
| B | 0.00 | 1821/5107 | 4.1934 | 2433 | 47.64% | +0 |
| B | 0.10 | 1821/5107 | 4.1330 | 2441 | 47.80% | +8 |
| B | 0.20 | 1821/5107 | 4.1242 | 2454 | 48.05% | +21 |

Both splits meet the transfer criterion. The comparison measures next-token prediction. It makes no claim about training speed or functional code correctness.

## Validation and exclusions

| Maximum weight | A bits per token | B bits per token | Pooled bits per token |
|---:|---:|---:|---:|
| 0.00 | 3.7059 | 3.7660 | 3.7372 |
| 0.05 | 3.6368 | 3.7301 | 3.6854 |
| 0.10 | 3.6232 | 3.7260 | 3.6768 |
| 0.20 | 3.6119 | 3.7276 | 3.6721 |
| 0.40 | 3.6130 | 3.7459 | 3.6822 |
| 0.80 | 3.6659 | 3.8218 | 3.7471 |

The tokenizer reads each window independently. The first token has no target score. Rows that split a UTF-8 character are skipped. The pretrained corpus may overlap the evaluation projects.

- Split A excluded 1 training, 0 validation and 0 test windows.
- Split B excluded 0 training, 0 validation and 0 test windows.
