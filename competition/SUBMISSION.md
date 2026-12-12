# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Qwen3 scores just the real reply targets. The final label has no subsequent target to predict, so its embedding can be omitted. Each document keeps its original rotary positions and has separate attention boundaries. Training can save the last layers for backward if the remaining memory covers loss, gradients and optimizer state. The Hopper optimizer shares descriptor transfers across updates while preserving its single-parameter kernels.

Related public entries listed in the manifest cover packing, checkpoint retention or optimizer grouping. The implementation here uses a separate prefix layout, explicit allocation accounting and singleton descriptor staging.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bikz, 2026-12-07
