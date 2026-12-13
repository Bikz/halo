# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @Bikz
- Branch of the public fork that holds the final code: opt-mistral

[Interactive writeup](https://huggingface.co/spaces/bikrambrar/halo-mistral-bikz)

## What changed and why

Filtering changes which documents land together. We fill groups with surviving text across Arrow chunk boundaries, tokenize them in parallel and commit them in source order. That preserves the original best-fit ties. When the tokenizer or worker budget is unsuitable, Halo keeps its existing route.

## Result

**7.9331× preparation throughput** on 16 pinned CPUs. The median rose from 1,519.3 to 12,052.5 input rows/s over three interleaved pairs after a warm-up per side. Median launch time fell from 95.4 to 38.7 seconds.

All four checks passed. For the same 100,000 inputs we matched all 88 ordered digest blocks, 22,345 packed rows and 91,192,682 tokens. [Kit result](artifacts/opt-mistral-result.json) · [Report](artifacts/opt-mistral-report.log)

## How to reproduce

Use an isolated 16-CPU host with a fresh cache for each checkout. The stock command took 142.646 seconds and the candidate took 83.278 seconds (1.39 minutes) on Hugging Face Jobs. No GPU is needed.

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## What it builds on

We extended [Halo’s preparation code](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/halo/data/preprocessed/preparation.py) and [coordinated mapping](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/halo/data/pipeline/coordinated_map.py), using TRL packing semantics, Arrow, Tokenizers and Gigatoken. OpenAI Codex (GPT-6) helped implement and test the change. The selected Codex records run from design through the CPU verdict. We omitted prompts, personal details and unrelated activity.

## Limits

This measures plain text with the pinned tokenizer, appended EOS and best-fit packing in scratch scope. Tokenizer structure, Unicode and library versions matter. The result covers data preparation. It makes no claim about training throughput or model quality.

## Acknowledgment

- Rules read and accepted by: @Bikz, 2026-12-07
