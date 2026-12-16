# Frozen model transfer check

Does a training-only suffix distribution help an existing [Qwen2.5-Coder-1.5B base model](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) on these projects? This secondary test measures next-token prediction only. It leaves the weights frozen and keeps a separate table at inference. It does not measure training speed.

Use the same 129-byte rows as the byte experiments. Skip any row that cuts a UTF-8 character, record the exclusions and tokenize each remaining row independently without special tokens. Predict every token after the first. Compare only within this tokenizer. Pretraining may already include some source files.

Count successors of two- and three-token prefixes within training rows. Use the longest matching suffix with at least two observations. For a suffix with N observations and token counts c, predict

`P(token) = (1 - m N / (N + 8)) P_model(token) + m c(token) / (N + 8)`.

Use the original distribution where no suffix qualifies. Choose one m from 0, 0.05, 0.1, 0.2, 0.4 and 0.8 by minimum pooled validation loss, breaking ties toward the smaller value. Score zero, a fixed 0.10 and the validation choice on both test sets. The criterion for a positive transfer result is lower bits per token and no decrease in top-1 accuracy on both splits for the validation choice, compared with zero. Publish misses as well as improvements.

Run [pretrained.py](pretrained.py) with PyTorch and Transformers on CUDA. The model revision is pinned and only safetensors weights are accepted. No model predictions are used as training targets. Only aggregate metrics, package versions and hashes are saved.
