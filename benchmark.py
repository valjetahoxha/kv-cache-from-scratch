"""Benchmark no cache vs. full KV cache vs. sliding window + attention sinks.

Writes results/RESULTS.md and three charts:
  latency_per_token.png  decode step latency as the sequence grows
  cache_memory.png       KV cache size as the sequence grows
  ppl_vs_budget.png      perplexity vs. KV cache budget, with/without sinks

Example:
  python benchmark.py --text-file wikitext2_test.txt
"""
import argparse
import os

import torch

from kv_cache import generate, load_gpt2, perplexity

MODES = ["none", "full", "sliding"]
LABELS = {"none": "No cache", "full": "Full KV cache",
          "sliding": "Sliding window + sinks"}


def tokenize(text, model_name):
    if model_name == "tiny":  # no tokenizer download: use bytes as token ids
        return list(text.encode("utf-8"))
    from transformers import GPT2TokenizerFast
    return GPT2TokenizerFast.from_pretrained(model_name).encode(text)


def moving_average(xs, k=9):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - k // 2)
        hi = min(len(xs), i + k // 2 + 1)
        out.append(sum(xs[lo:hi]) / (hi - lo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--text-offset", type=int, default=0,
                    help="token offset into the text where the prompt starts")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--new-tokens", type=int, default=512)
    ap.add_argument("--sinks", type=int, default=4)
    ap.add_argument("--window", type=int, default=124)
    ap.add_argument("--ppl-tokens", type=int, default=1024)
    ap.add_argument("--budgets", default="32,64,128,256,512")
    ap.add_argument("--repeats", type=int, default=5,
                    help="runs per mode; the median run (by tok/s) is reported")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = (f"{device} ({torch.cuda.get_device_name(0)})" if device == "cuda"
           else "cpu") + f", torch {torch.__version__}"
    print(env)

    model = load_gpt2(args.model, device)
    with open(args.text_file, encoding="utf-8", errors="ignore") as f:
        ids = tokenize(f.read(), args.model)[args.text_offset:]
    need = max(256, args.prompt_len)
    if len(ids) < need:
        raise SystemExit(f"Only {len(ids)} tokens of text found; "
                         f"the file is empty or too short (need {need}).")
    if args.prompt_len + args.new_tokens > model.n_positions:
        raise SystemExit("prompt + new tokens exceeds the model's context")

    prompt = torch.tensor([ids[:args.prompt_len]], device=device)

    # ---- speed and memory --------------------------------------------------
    for mode in MODES:  # warm-up: CUDA kernels, allocator
        generate(model, prompt, 16, mode, args.sinks, args.window)

    runs = {}
    for mode in MODES:
        trials = []
        for _ in range(args.repeats):
            toks, st = generate(model, prompt, args.new_tokens, mode,
                                args.sinks, args.window)
            steps = st["step_s"]
            last = steps[-64:]
            trials.append({
                "tokens": toks,
                "ttft_ms": st["ttft_s"] * 1e3,
                "tok_s": len(steps) / sum(steps),
                "last64_ms": sum(last) / len(last) * 1e3,
                "cache_mib": st["cache_mib"][-1],
                "step_ms": [s * 1e3 for s in steps],
                "cache_curve": st["cache_mib"],
            })
        trials.sort(key=lambda r: r["tok_s"])
        runs[mode] = trials[len(trials) // 2]
        runs[mode]["tok_s_range"] = (trials[0]["tok_s"], trials[-1]["tok_s"])
        r = runs[mode]
        print(f"{mode:>8}: TTFT {r['ttft_ms']:8.1f} ms | decode "
              f"{r['tok_s']:8.1f} tok/s | last-64 step {r['last64_ms']:6.2f} ms"
              f" | final cache {r['cache_mib']:6.1f} MiB"
              f" | tok/s range {r['tok_s_range'][0]:.1f}-{r['tok_s_range'][1]:.1f}")

    identical = torch.equal(runs["full"]["tokens"], runs["none"]["tokens"])
    print("Full-cache output identical to no-cache output:", identical)

    # ---- quality vs. cache budget -------------------------------------------
    n = min(args.ppl_tokens, model.n_positions, len(ids))
    x = torch.tensor([ids[:n]], device=device)
    budgets = [int(b) for b in args.budgets.split(",")]
    ppl_full = perplexity(model, x)
    ppl = {0: [], args.sinks: []}
    for s in ppl:
        for b in budgets:
            ppl[s].append(perplexity(model, x, n_sink=s, window=b - s))
    print(f"Perplexity over {n} tokens, full attention: {ppl_full:.2f}")
    for s, vals in ppl.items():
        print(f"  {s} sinks: " + ", ".join(
            f"budget {b}: {v:.1f}" for b, v in zip(budgets, vals)))

    # ---- charts --------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    plt.figure(figsize=(7, 4))
    for mode in MODES:
        plt.plot(moving_average(runs[mode]["step_ms"]), label=LABELS[mode])
    plt.xlabel("Generated token #")
    plt.ylabel("Decode step latency (ms)")
    plt.title("Per-token latency as the sequence grows")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/latency_per_token.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    for mode in ["full", "sliding"]:
        plt.plot(runs[mode]["cache_curve"], label=LABELS[mode])
    plt.xlabel("Generated token #")
    plt.ylabel("KV cache size (MiB)")
    plt.title("KV cache memory as the sequence grows")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/cache_memory.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    for s, vals in ppl.items():
        plt.plot(budgets, vals, "o-", label=f"sliding window, {s} sink tokens")
    plt.axhline(ppl_full, color="gray", ls="--", label="full attention")
    plt.xscale("log")
    plt.xlabel("KV cache budget (tokens)")
    plt.ylabel("Perplexity (lower is better)")
    plt.title("Quality vs. cache size")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/ppl_vs_budget.png", dpi=150)
    plt.close()

    # ---- report --------------------------------------------------------------
    f, s = runs["full"], runs["sliding"]
    lines = [
        "# Results", "",
        f"Environment: {env}", "",
        f"Model: `{args.model}` (float32), prompt {args.prompt_len} tokens, "
        f"{args.new_tokens} generated tokens, sliding cache = {args.sinks} "
        f"sinks + {args.window} window. Each mode was run {args.repeats} "
        f"times; the median run (by decode tok/s) is shown.", "",
        "## Decode speed and memory", "",
        "| Mode | Time to first token (ms) | Decode tok/s (min-max) | Step "
        "latency, last 64 tokens (ms) | Final KV cache (MiB) |",
        "|---|---|---|---|---|",
    ]
    for mode in MODES:
        r = runs[mode]
        lo, hi = r["tok_s_range"]
        lines.append(f"| {mode} | {r['ttft_ms']:.1f} | {r['tok_s']:.1f} "
                     f"({lo:.0f}-{hi:.0f}) | "
                     f"{r['last64_ms']:.2f} | {r['cache_mib']:.1f} |")
    lines += [
        "",
        f"- Full KV cache decode speedup over no cache: "
        f"**{f['tok_s'] / runs['none']['tok_s']:.1f}x**",
        f"- Sliding cache uses **{f['cache_mib'] / s['cache_mib']:.1f}x less** "
        f"KV memory than the full cache at the end of generation",
        f"- Cached greedy output identical to uncached: **{identical}**",
        "",
        f"## Perplexity vs. KV cache budget ({n} tokens of "
        f"`{os.path.basename(args.text_file)}`)", "",
        f"Full attention: **{ppl_full:.2f}**", "",
        "| Budget (tokens) | " + " | ".join(str(b) for b in budgets) + " |",
        "|---|" + "---|" * len(budgets),
    ]
    for s_, vals in ppl.items():
        lines.append(f"| {s_} sinks | " + " | ".join(f"{v:.1f}" for v in vals)
                     + " |")
    lines += ["",
              "![Per-token latency](latency_per_token.png)",
              "![KV cache memory](cache_memory.png)",
              "![Perplexity vs. budget](ppl_vs_budget.png)", ""]
    with open(f"{args.out}/RESULTS.md", "w") as fh:
        fh.write("\n".join(lines))
    print(f"Wrote {args.out}/RESULTS.md and charts")


if __name__ == "__main__":
    main()
