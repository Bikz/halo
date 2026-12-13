# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-nemotron

[Interactive writeup](https://huggingface.co/spaces/bikrambrar/halo-nemotron-bikz)

## What changed and why

With FlashAttention 4, the offline scorer calls the Nemotron backbone once per row. The trainer now joins real spans for one backbone pass, scores the packed targets and restores each completion window. Attention, convolution and the Mamba scan each respect document boundaries. Experts see a larger dispatch while the objective, optimizer and shared output projection stay unchanged.

## Result

2.84 to 11.2 samples/s/GPU (3.9520×) on 8× B200, seed 42, 3 interleaved repeats per side.

| Reference point | Base | Packed |
|---|---:|---:|
| seq 6k, batch 8 | 2.84 | 11.2 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Use one node with 8 B200 GPUs. A cold run on the candidate took 8.23 minutes including the model download and data build. [Paired result](artifacts/opt-nemotron-result.json).

[Official report and all per-step logs](artifacts/opt-nemotron-logs.tar.gz) include both discarded warm-ups.

## What it builds on

OpenAI Codex (GPT-6) helped implement, test and analyze the trainer. Claude Opus 5.5 contributed early profiling and the packing proposal. Google Antigravity with Gemini helped scope the workloads. We did not record the Gemini version.

Privacy-filtered Codex session records cover design, implementation, local tests, the GPU comparison and cold verification. We omitted unrelated material, private details, other agents’ sessions and repetitive status checks.

Halo’s [packed GRPO scorer](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/grpo/logprob_scoring.py) and [Nemotron-H segmented scan](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/models/families/nemotron_h.py).

We nominate the shared Modal workflow once, on opt-nemotron. The same cache and replay design also served Glimmer.

## Limits

The B200 result uses FlashAttention 4 with zero attention dropout. Check the effective attention probability. Disabling dropout modules alone can leave it active. In a CPU test of backend selection (EXP-032), nonzero attention dropout on Hopper could trigger a FlashAttention 3 error where stock Halo chose SDPA. A CPU simulation of FlashAttention 2 showed that packing can change scores and gradients even with identical seeds. A follow-up CPU test (EXP-038) restored the stock selector and skipped packing when attention dropout was active. That fix is absent from the measured commit. Use stock Halo if attention dropout is nonzero. We did not measure online generation or long-run quality. This offline path requires chunked scoring, disabled dropout, no KL penalty and fixed router bias. Longer groups can raise peak memory. Kernel rounding can change the exact loss trajectory.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bikz, 2026-12-07
