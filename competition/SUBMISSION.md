# Gemma 4 shares expert capacity across retained layers

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Ranks agree how many final layers to retain. Each owner pools its expert allowance across them. Excess work can replay locally without changing the collective schedule. We also route fewer rows, retry with padding on an empty bank, isolate grouped attention rows and batch compatible BF16 optimizer calls.

## Result

Three scored pairs on eight H200s, seed 42, gave **1.5280908196×** steady throughput. All kit checks passed.

| Measured point | Stock | Candidate |
|---|---:|---:|
| Samples/s/GPU, seq 6k, batch 8 | 5.58 | 8.53 |
| Peak allocated GiB | 51.4 | 87.5 |

## How to reproduce

```sh
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-offline-grpo-ep8 --point 6144x8
```

Use Halo 1.3.0 on one eight-H200 node. [Paired result](artifacts/opt-gemma-result.json) · [Report](artifacts/opt-gemma-report.md) · [Study](https://huggingface.co/spaces/bikrambrar/halo-gemma)

The separate candidate command returned zero after 298.304 seconds from empty caches, including downloads. Its worker failed when the audit rejected an escaped or chained raw path before hashing any raw files. The precise cause is unknown. The manifest rounds this observation up to 4.98 minutes. No verified cold pair.

## What it builds on

[An earlier Gemma entry](https://github.com/valtteri-hashlist/halo/blob/e67ebf40d98285342a479780f79d80fa749d6ae5/competition/submission.yaml) describes attention batching and checkpoint coordination. It inspired a selective vocabulary head trial we discarded after a BF16 gradient difference.

The submission includes selected OpenAI Codex (GPT-6) excerpts covering design, local tests, GPU diagnostics, the standalone audit failure and the paired comparison through its verdict. Personal details, unrelated work and repeated polls were omitted.

## Limits

Peak allocation rises. Full BF16 training only. Leave NEFTune unset. Partial freezing can undercount gathers. Avoid cross-dtype aliases. A narrow gradient test failed even on self-comparisons. No bitwise claim.

## Acknowledgment

- Rules read and accepted by: @Bikz, 2026-12-07
