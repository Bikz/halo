# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Changing projection shapes can change expert selection and bf16 gradients. Gemma keeps the original attention, router and language head projections. It dispatches only the rows needed for attention or supervision and reuses their indices during checkpoint replay. Sliding attention groups tile-aligned rows while keeping their masks separate.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

We tested the selective language head described in [earlier public work](https://github.com/valtteri-hashlist/halo/blob/e67ebf40d98285342a479780f79d80fa749d6ae5/competition/submission.yaml). We dropped that change after a bf16 backward check exposed a difference in the hidden-state gradient.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bikz, 2026-12-07
