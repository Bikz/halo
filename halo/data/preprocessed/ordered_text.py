"""Ordered packed raw-text bakes in bounded batches, with HF handling ambiguous pretokenization."""

import json
import logging
import unicodedata
from bisect import bisect_left, insort
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from itertools import islice
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline import coordinated_map as maps
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import _equivalence_probes, gigatoken

try:
    import awkward as ak
except ImportError:
    ak = None


logger = logging.getLogger(__name__)
_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])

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
    try:
        parts = json.loads(pre.__getstate__()).get("pretokenizers", [])
    except Exception:
        # Custom Python splitters raise an untyped exception when asked to serialize.
        return False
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
    try:
        if (
            metadata.version("gigatoken"),
            metadata.version("tokenizers"),
            pa.__version__,
            unicodedata.unidata_version,
        ) != ("0.9.0", "0.23.1", "24.0.0", "15.0.0"):
            return None
    except metadata.PackageNotFoundError:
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
        or tokenizer.eos_token_id is None
        or not 0 <= tokenizer.eos_token_id < 2**31
        or hf.normalizer is not None
        or hf.encode_special_tokens
        or hf.truncation
        or hf.padding
        or any(t.lstrip or t.rstrip or t.single_word or t.normalized for t in hf.get_added_tokens_decoder().values())
    ):
        return None
    # A literal outside the byte alphabet can shadow a multibyte sequence in the alternate encoder.
    vocab = hf.get_vocab(with_added_tokens=False)
    alphabet = set(ByteLevel.alphabet())
    if not alphabet.issubset(vocab) or not set("".join(vocab)).issubset(alphabet):
        return None
    if max(vocab.values()) >= len(vocab) or len(set(vocab.values())) != len(vocab):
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


def _encode(docs, encoder, parallel=None):
    # Rust consumes a non-null string array with rebased int64 offsets, including on Arrow slices.
    strings = docs.cast(pa.large_string())
    _, cuts, raw = strings.buffers()
    offsets = np.frombuffer(cuts, np.int64)[strings.offset : strings.offset + len(strings) + 1]
    view = pa.Array.from_buffers(
        pa.large_string(),
        len(strings),
        [None, pa.py_buffer(offsets - offsets[0]), raw.slice(offsets[0], offsets[-1] - offsets[0])],
    )
    encoded = ak.to_arrow(encoder.encode_batch(ak.from_arrow(view), parallel=parallel), extensionarray=False)
    spans, slab = encoded.offsets.to_numpy(), memoryview(encoded.values.to_numpy())
    return [slab[i:j] for i, j in zip(spans[:-1], spans[1:], strict=True)]


def _process(docs, *, encoder, hf, eos, capacity, parallel=None):
    # Never send a disputed document to the alternate splitter.
    uncertain = pc.match_substring_regex(docs, _DISPUTED)
    count = pc.sum(uncertain).as_py()
    if count:
        known = pc.filter(docs, pc.invert(uncertain))
        rows = _encode(known, encoder, parallel) if len(known) else []
        for i in pc.indices_nonzero(uncertain).to_pylist():
            ids = hf.encode(docs[i].as_py(), add_special_tokens=False).ids
            rows.insert(i, np.asarray(ids, np.uint32))
    else:
        rows = _encode(docs, encoder, parallel)
    if len(rows) != len(docs):
        raise RuntimeError("The tokenizer changed the number of documents in a batch.")
    return _pack(rows, eos, capacity), len(docs), count


def _write(dataset, tokenizer, config, split):
    encoder = _encoder(tokenizer)
    if encoder is None:
        logger.info(
            "Using Halo's row tokenizer for %s because the installed backend or tokenizer is incompatible with batch encoding.",
            split,
        )
        return None
    available = available_cpu_count()
    workers = max(1, min(available, maps.resolve_map_num_proc(config.num_proc)))
    work = partial(
        _process,
        encoder=encoder,
        # Share Rayon's pool only at the full CPU allocation. Gigatoken's auto mode also
        # falls back to serial inside multiprocessing workers and after fork.
        parallel=None if workers == available and workers > 1 else False,
        hf=tokenizer.backend_tokenizer,
        eos=tokenizer.eos_token_id,
        capacity=config.max_length,
    )
    kept = delegated = 0
    with (
        NamedTemporaryFile(suffix=".arrow", dir=maps._scratch_cache_dir, delete=False) as file,
        ThreadPoolExecutor(workers) as pool,
    ):
        jobs = (pool.submit(work, block) for block in _groups(dataset, config.text_field))
        queue = deque(islice(jobs, workers))
        if not queue:
            logger.info("No raw text to batch in %s. Running the standard row rejection checks.", split)
            return None
        with pa.ipc.new_stream(file, _SCHEMA) as writer:
            while queue:
                table, documents, uncertain = queue.popleft().result()
                if job := next(jobs, None):
                    queue.append(job)
                kept += documents
                delegated += uncertain
                writer.write_table(table)
    logger.info(
        "Packed %s documents in order with %s workers using Gigatoken for %s and the HF tokenizer for %s.",
        kept,
        workers,
        kept - delegated,
        delegated,
    )
    report_rejected_rows(len(dataset), kept, f"tokenization of '{split}' (rows over max_length={config.max_length})")
    return Dataset.from_file(file.name)


def uses_packed_text(config):
    return (
        config.pack_sequences
        and not config.is_vlm
        and config.mode == "text"
        and not config.train_on_completions_only
        and config.packing_strategy == "bfd"
        and config.max_length > 0
        and config.tokenizer_backend == "hf"
        and config.append_eos
        and not config.reasoning_effort_field
    )


def packed_text(dataset, tokenizer, config, split):
    """Packed rows in scratch scope only. Return None for Halo to run its normal map and pack."""
    if not uses_packed_text(config) or not maps._scratch_cache_dir:
        return None
    if (
        "input_ids" in dataset.column_names
        or "attention_mask" in dataset.column_names
        or dataset.format["type"] is not None
        or getattr(dataset.features.get(config.text_field), "dtype", None) not in ("string", "large_string")
    ):
        logger.info("Using Halo's row tokenizer for %s to preserve the source schema or format.", split)
        return None
    return maps.run_load_rank_first(
        partial(_write, dataset, tokenizer, config, split), f"encoding and packing {split}"
    )
