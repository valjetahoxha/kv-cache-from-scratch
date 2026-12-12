# KV Cache from Scratch

A key–value (KV) cache for transformer decoding, implemented from scratch in PyTorch and benchmarked on GPT-2. It compares three modes:

- **No cache:** recompute attention over the whole sequence at every step
- **Full KV cache:** store past keys/values and attend over all of them
- **Sliding window + attention sinks:** keep the first 4 tokens ("sinks") plus a rolling window of the most recent 124, so memory stays bounded

## Results

Tesla T4, PyTorch 2.14, `gpt2` (float32), 32-token prompt, 512 generated tokens.

| Mode | Time to first token (ms) | Decode tok/s | Step latency, last 64 tokens (ms) | Final KV cache (MiB) |
|---|---|---|---|---|
| No cache | 6.6 | 41.4 | 40.24 | 0.0 |
| Full KV cache | 5.5 | 202.0 | 5.09 | 38.2 |
| Sliding window + sinks | 5.6 | 198.3 | 4.93 | 9.0 |

- The full KV cache decodes **4.9× faster** than no cache, and its greedy output is **token-for-token identical**.
- The sliding cache uses **4.2× less KV memory** than the full cache, at almost the same speed.

### Per-token latency
Without a cache, each step costs more as the sequence grows. With a cache, the cost per step stays flat.

![Per-token latency](results/latency_per_token.png)

### KV cache memory

![KV cache memory](results/cache_memory.png)

### Quality vs. cache budget
A sliding window without sink tokens makes perplexity blow up at small budgets. Keeping 4 sink tokens keeps it close to full attention, which matches the attention-sink finding from StreamingLLM.

![Perplexity vs. cache budget](results/ppl_vs_budget.png)

## Correctness tests

Speed numbers only mean something if the cached model computes the same thing as the uncached one. The test suite checks that:

- the full cache matches no-cache attention
- the sliding cache matches equivalently masked attention, with and without sinks
- generation produces the same tokens with and without the cache

## Run it

Open `kv_cache_colab.ipynb` in Google Colab, choose a **T4 GPU** runtime and run the cells in order.
