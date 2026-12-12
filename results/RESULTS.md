# Results

Environment: cuda (Tesla T4), torch 2.14.1+cu130

Model: `gpt2` (float32), prompt 32 tokens, 512 generated tokens, sliding cache = 4 sinks + 124 window.

## Decode speed and memory

| Mode | Time to first token (ms) | Decode tok/s | Step latency, last 64 tokens (ms) | Final KV cache (MiB) |
|---|---|---|---|---|
| none | 6.6 | 41.4 | 40.24 | 0.0 |
| full | 5.5 | 202.0 | 5.09 | 38.2 |
| sliding | 5.6 | 198.3 | 4.93 | 9.0 |

- Full KV cache decode speedup over no cache: **4.9x**
- Sliding cache uses **4.2x less** KV memory than the full cache at the end of generation
- Cached greedy output identical to uncached: **True**

