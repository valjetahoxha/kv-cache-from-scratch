# Results

Environment: cuda (Tesla T4), torch 2.14.1+cu130

Model: `gpt2` (float32), prompt 32 tokens, 512 generated tokens, sliding cache = 4 sinks + 124 window.

## Decode speed and memory

| Mode | Time to first token (ms) | Decode tok/s | Step latency, last 64 tokens (ms) | Final KV cache (MiB) |
|---|---|---|---|---|
| none | 7.9 | 46.3 | 35.99 | 0.0 |
| full | 9.2 | 115.9 | 9.73 | 38.2 |
| sliding | 14.7 | 145.3 | 6.88 | 9.0 |

- Full KV cache decode speedup over no cache: **2.5x**
- Sliding cache uses **4.2x less** KV memory than the full cache at the end of generation
- Cached greedy output identical to uncached: **True**

## Perplexity vs. KV cache budget (1024 tokens of `wikitext2_test.txt`)

Full attention: **15.93**

| Budget (tokens) | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| 0 sinks | 22437.0 | 8940.5 | 4066.3 | 1233.8 | 59.7 |
| 4 sinks | 127.7 | 76.5 | 55.5 | 41.0 | 21.1 |

![Per-token latency](latency_per_token.png)
![KV cache memory](cache_memory.png)
![Perplexity vs. budget](ppl_vs_budget.png)
