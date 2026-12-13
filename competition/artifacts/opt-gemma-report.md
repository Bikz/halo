# Stock reference report

```text
gemma4-26b-a4b-offline-grpo-ep8: base b33183caa566, head e150ed34df68
point                   base samples/s/GPU  head samples/s/GPU  speedup  base GiB  head GiB  checks
seq 6k, batch 8                       5.58                8.53    1.528      51.4      87.5  finite_loss ok, batch_digests ok, step1_loss ok, loss_mean ok
gain (geometric mean over 1 of 1 points): 1.528 (+52.8%, 1 points outside noise)

result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 5.58
  value: 8.53
  conditions: 'reference row gemma4-26b-a4b-offline-grpo-ep8 (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded
    warm-up launch per side per point, 3 interleaved repeats per side, base b33183caa566f75af85d7d9d71b53f28ac91bd47, gain
    1.5281 (+52.81%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0
    (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak allocated
    GiB, base/head: seq 6k, batch 8 51.4/87.5. Median seconds from launch to the end of step 1, base/head: seq 6k, batch 8
    128.8/128.2. Median seconds from launch to the start of the measured window, base/head: seq 6k, batch 8 135.0/132.2. Step-1
    gradient norm, the base''s median and range and the head''s median, printed and not judged: seq 6k, batch 8 14.5 (14.5
    to 14.5)/14.5. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they
    held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k, batch
    8 627/627, as the first base repeat.'
  points:
  - label: seq 6k, batch 8
    baseline: 5.58
    value: 8.53

```
