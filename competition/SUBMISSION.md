# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: modal
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-meta

[Interactive writeup](https://huggingface.co/spaces/bikrambrar/halo-glimmer-bikz)

## What changed and why

Most decoder slots in this Glimmer run held padding. Packing removes those slots, but resetting positions can change the rounded rotary factors. We pass FlashAttention the row boundaries separately and keep each token’s original column for rotation. Glimmer’s own head then projects only the positions that predict completion tokens.

## Result

**1.79675× steady throughput** on one node of eight B200s, seed 42. After one warm-up per side, Halo interleaved two runs per side. The ratio uses unrounded medians over steps 6–100.

| Point | Base samples/s/GPU | Packed samples/s/GPU |
|---|---:|---:|
| 4,096-token completion cap, batch 8 per GPU | 3.00614 | 5.40128 |

All required checks passed. The mean-loss gap over steps 2–100 was 0.00146995 against a limit of 0.00187774, or **78.3%** of the allowance. Smaller variation across repeats could narrow that limit. [Kit result](artifacts/opt-meta-result.json) · [Report and recordings](artifacts/opt-meta-logs.tar.gz)

## How to reproduce

Use Halo’s Blackwell 1.3.0 image and a fresh data root for each checkout.

```bash
env HALO_DATASET_NUM_PROC=4 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

With staged weights the candidate took **317.65 s** (5.3 minutes) and the base 415.22 s, including data preparation and excluding the initial model download. In a separate test with an empty Hub cache, the candidate command completed in 556.107628871 seconds (9.27 minutes). The subsequent raw SHA-256 audit failed on four files. Its path check refused both model shards, the tokenizer and the training input.

## What it builds on

Halo’s [offline scorer](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/grpo/offline/trainer.py) and [packed inputs](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/grpo/packed_forward.py) supply the original training path and document layout. Modal hosted the comparison. Codex (GPT-6) assisted with implementation and tests. Claude Opus 5.5 contributed early profiling. Google Antigravity (Gemini) helped scope workloads.

We nominate the shared Modal workflow once, on opt-nemotron. Glimmer shows how the same replay design works on a different model. We checked the updated replay tools offline after the paired run. The selected Codex records cover design, local parity and the paired verdict. They omit prompts, personal details, other agents’ sessions and the later cold test.

## Limits

Tested on one text-only offline GRPO row with full fine-tuning, FlashAttention 4, full logits, multiple rows per device, dropout disabled, no KL penalty and no tensor, context or pipeline parallelism. Leave neftune_noise_alpha unset. BF16 rounding can change the training path. Two repeats cannot establish long-run quality or online throughput. Four commands can exceed the 30-minute rerun budget if downloads recur. Stock was timed with staged weights only.

## Acknowledgment

- Rules read and accepted by: @Bikz, 2026-12-07
