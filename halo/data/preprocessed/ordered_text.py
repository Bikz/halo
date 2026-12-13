"""Ordered packed raw-text bakes in bounded batches, with HF handling ambiguous pretokenization."""

import json
import unicodedata
from bisect import bisect_left, insort
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers.models import BPE
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline import coordinated_map as maps
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.model_loading.tokenizer_backend import _equivalence_probes, gigatoken

try:
    import awkward as ak
except ImportError:
    ak = None


# Unicode class changes between pretokenizers include new scripts and a lower-case phonetic letter.
_DISPUTED = r"[^\p{L}\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}]|\x{295}"


def _groups(dataset, field):
    """Start every packer's group after rejection, independent of Arrow batches and worker count."""
    limit = maps._PACK_BATCH_ROWS
    carry = []
    size = 0
    for table in dataset.select_columns([field]).with_format("arrow").iter(batch_size=limit):
        for part in table[field].chunks:
            lengths = pc.binary_length(part)
            if part.null_count or pc.min(lengths).as_py() == 0:
                part = pc.filter(part, pc.greater(lengths, 0))
            if len(part) + size >= limit:
                take = limit - size
                yield pa.concat_arrays([*carry, part.slice(0, take)]) if carry else part.slice(0, take)
                size, carry, part = 0, [], part.slice(take)
            if len(part):
                carry.append(part)
                size += len(part)
    if carry:
        yield pa.concat_arrays(carry)


# These are the two text steps of the original Tekken tokenizer. Other split rules use Halo.
_TEKKEN_SPLIT = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _tekken(pre):
    if pre is None:
        return False
    parts = json.loads(pre.__getstate__()).get("pretokenizers", [])
    return (
        len(parts) == 2
        and parts[0] == {"type": "Split", "pattern": {"Regex": _TEKKEN_SPLIT}, "behavior": "Isolated", "invert": False}
        and parts[1].get("type") == "ByteLevel"
        and parts[1].get("add_prefix_space") is False
        and parts[1].get("use_regex") is False
    )


def _encoder(tokenizer):
    if gigatoken is None or ak is None or type(tokenizer) is not TokenizersBackend:
        return None
    hf = tokenizer.backend_tokenizer
    if (
        type(hf.model) is not BPE
        or not hf.model.ignore_merges
        or hf.model.byte_fallback
        or hf.model.unk_token is not None
        or hf.model.end_of_word_suffix
        or hf.model.continuing_subword_prefix
        or not _tekken(hf.pre_tokenizer)
        or hf.model.dropout
        or tokenizer.split_special_tokens
        or not 0 <= tokenizer.eos_token_id < 2**31
        or unicodedata.unidata_version != "15.0.0"
        or metadata.version("gigatoken") != "0.9.0"
        or metadata.version("tokenizers") != "0.23.1"
        or hf.normalizer is not None
        or hf.encode_special_tokens
        or hf.truncation
        or hf.padding
        or any(t.lstrip or t.rstrip or t.single_word or t.normalized for t in hf.get_added_tokens_decoder().values())
    ):
        return None
    try:
        encoder = gigatoken.Tokenizer(tokenizer)
        probes = _equivalence_probes(tokenizer)
        for doc, ids in zip(probes, encoder.encode_batch(probes, parallel=False), strict=True):
            if not np.array_equal(
                np.asarray(ids), tokenizer(doc, add_special_tokens=False, truncation=False)["input_ids"]
            ):
                return None
    except (ValueError, TypeError, RuntimeError, NotImplementedError):
        return None
    return encoder


def _pack(rows, eos, capacity):
    # A queue ordered by remaining space, then last arrival, exactly models FIFO ties.
    lengths = [min(len(row) + 1, capacity) for row in rows]
    bins, available = [], []
    for time, i in enumerate(sorted(range(len(rows)), key=lengths.__getitem__, reverse=True)):
        length = lengths[i]
        j = bisect_left(available, (length,))
        if j == len(available):
            space, target = capacity, len(bins)
            bins.append([])
        else:
            space, _, target = available.pop(j)
        bins[target].append(i)
        if space > length:
            insort(available, (space - length, time, target))

    # Materialize just the used prefix, directly in bin order.
    order = [i for group in bins for i in group]
    n = np.array(lengths, dtype=np.int32)[order]
    cuts = np.cumsum([0, *(len(group) for group in bins)])
    ends = np.cumsum([0, *n], dtype=np.int64)
    data = np.empty(ends[-1], np.uint32)
    dest = memoryview(data)
    for i, start, stop in zip(order, ends[:-1], ends[1:], strict=True):
        src = rows[i]
        if len(src) < capacity:
            dest[start : int(stop) - 1] = src
            data[int(stop) - 1] = eos
        else:
            dest[start:stop] = src[:capacity]
    ids = pa.ListArray.from_arrays(pa.array(ends[cuts], type=pa.int32()), data.view(np.int32))
    parts = pa.ListArray.from_arrays(pa.array(cuts, type=pa.int32()), n)
    return pa.table({"input_ids": ids, "seq_lengths": parts})


def _process(docs, *, encoder, hf, eos, capacity):
    # Strip empty validity masks and rebase sliced Arrow strings before handing offsets to Rust.
    strings = docs.cast(pa.large_string())
    _, cuts, raw = strings.buffers()
    offsets = np.frombuffer(cuts, np.int64)[strings.offset : strings.offset + len(strings) + 1]
    view = pa.Array.from_buffers(
        pa.large_string(),
        len(strings),
        [None, pa.py_buffer(offsets - offsets[0]), raw.slice(offsets[0], offsets[-1] - offsets[0])],
    )
    batch = encoder.encode_batch(ak.from_arrow(view), parallel=False)
    encoded = ak.to_arrow(batch, extensionarray=False)
    spans = encoded.offsets.to_numpy()
    slab = memoryview(encoded.values.to_numpy())
    rows = [slab[i:j] for i, j in zip(spans[:-1], spans[1:], strict=True)]
    for i in np.flatnonzero(pc.match_substring_regex(view, _DISPUTED).to_numpy(zero_copy_only=False)):
        rows[i] = np.asarray(hf.encode(view[int(i)].as_py(), add_special_tokens=False).ids, np.uint32)
    return _pack(rows, eos, capacity)


def _write(dataset, tokenizer, config, split):
    encoder = _encoder(tokenizer)
    if encoder is None:
        return None
    workers = max(1, maps.resolve_map_num_proc(config.num_proc))
    work = partial(
        _process,
        encoder=encoder,
        hf=tokenizer.backend_tokenizer,
        eos=tokenizer.eos_token_id,
        capacity=config.max_length,
    )
    queue = deque()
    groups = iter(_groups(dataset, config.text_field))
    kept = 0
    with (
        NamedTemporaryFile(suffix=".arrow", dir=maps._scratch_cache_dir, delete=False) as file,
        ThreadPoolExecutor(workers) as pool,
    ):
        for block in groups:
            kept += len(block)
            queue.append(pool.submit(work, block))
            if len(queue) >= 2 * workers:
                break
        if not queue:
            return None
        first = queue.popleft().result()
        with pa.ipc.new_stream(file, first.schema) as writer:
            writer.write_table(first)
            for block in groups:
                kept += len(block)
                queue.append(pool.submit(work, block))
                writer.write_table(queue.popleft().result())
            while queue:
                writer.write_table(queue.popleft().result())
    report_rejected_rows(len(dataset), kept, f"tokenization of '{split}' (rows over max_length={config.max_length})")
    return Dataset.from_file(file.name)


def uses_packed_text(config):
    return (
        not config.is_vlm
        and config.mode == "text"
        and not config.train_on_completions_only
        and config.pack_sequences
        and config.packing_strategy == "bfd"
        and config.max_length > 0
        and config.tokenizer_backend == "hf"
        and config.append_eos
        and not config.reasoning_effort_field
    )


def packed_text(dataset, tokenizer, config, split):
    if (
        not uses_packed_text(config)
        or not maps._scratch_cache_dir
        or tokenizer.eos_token_id is None
        or "input_ids" in dataset.column_names
        or "attention_mask" in dataset.column_names
        or dataset.format["type"] is not None
        or getattr(dataset.features.get(config.text_field), "dtype", None) not in ("string", "large_string")
    ):
        return None
    return maps.run_load_rank_first(
        partial(_write, dataset, tokenizer, config, split), f"encoding and packing {split}"
    )
