# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: lovable
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-hf

[Interactive writeup](https://huggingface.co/spaces/bikrambrar/halo-qwen-bikz) · [Lovable repeat explorer](https://halo-training-lab.lovable.app/#opt-hf/compare/6144x8)

## What changed and why

Skip each answer’s final decoder input while retaining its label. Preserve rotary positions and isolate documents in FlashAttention 3. Save eligible layers for backward within a memory budget. Share optimizer transfers while preserving per-parameter arithmetic.

## Result

Qwen3-4B offline GRPO on one H200, BF16, seed 42. The geometric mean rose from 7.22 to 16.7 samples/s/GPU. Unrounded rates give **2.310645×** across both points. The kit passed both points with three interleaved repeats per side.

| Reference point | Base | Candidate |
|---|---:|---:|
| seq 6k, batch 1 | 4.58 | 7.39 |
| seq 6k, batch 8 | 11.4 | 37.7 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One H200 took 1.43 minutes from an empty cache for this point and 1,212.7 seconds with prepared assets for the paired comparison. [Paired result](artifacts/opt-hf-result.json) and [recordings](artifacts/opt-hf-logs.tar.gz).

## What it builds on

Related public work on packing, retaining activations and optimizer tuning by [Droptops](https://github.com/Droptops/halo/blob/0dbaacd9a1d2e84694f82a32b87008a6867e9bc2/competition/submission.yaml), [Gogo2015](https://github.com/Gogo2015/halo/blob/26142b0b0a75639aa7b7e8ce886fcee59cb8cf8c/competition/submission.yaml), [valtteri-hashlist](https://github.com/valtteri-hashlist/halo/blob/dc4920aa2c6bba3347b693c6a0bc8f25aad680d3/competition/submission.yaml), [tkharisov7](https://github.com/tkharisov7/halo/blob/ca0e2b4d016f2ffb896167d4bb7ee3a4e77264b8/competition/submission.yaml). This submission contributes the strict prefix layout, explicit memory accounting and shared descriptor transfers.

## Limits

Batch eight used 14.33 GiB more peak allocated memory. Use native Qwen3, automatic FlashAttention 3 on Hopper, default rotary positions and no sliding windows, adapters, dropout, KL or NEFTune. The offline collator supplies nonempty left-padded prompts and right-padded answers. Internal answer gaps can shift predictors. We rejected a later revision after two mean-loss failures. Its logged losses and gradient norms matched this candidate step for step while the baseline varied. A rerun can fail.

## Agent records

The Codex session records cover design, implementation, local testing, the GPU comparison and cold verification. We removed unrelated work, private details and repeated status checks. The later Lovable work covers the interactive study only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bikz, 2026-12-07
