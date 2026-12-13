#!/usr/bin/env python
"""The optimized bake must preserve HF documents and TRL's exact order, including before truncation."""

import unicodedata
from importlib import metadata
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline import coordinated_map as maps
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import ordered_text as batch
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.models import MISTRAL3_119B_MOE, NEMOTRON_3_5_LIGHTNING
from tests.common.tokenizers import load_cached_tokenizer


def _trl(rows, capacity):
    ids = pa.array(rows, type=pa.list_(pa.int32()))
    return maps._TRL_PACKERS["bfd"](pa.table({"input_ids": ids}), capacity)


@pytest.mark.parametrize("capacity", [1, 7, 11, 137, 4097])
def test_tied_bins_and_eos_clipping_match_trl(capacity):
    sizes = [6, 6, 4, 4, 0, 1, 1, 3, 1, 2, 2, 5, 5, capacity - 1, capacity, capacity + 1]
    rows = [np.arange(1 + n, dtype=np.uint32)[1:] + 8192 * i for i, n in enumerate(sizes)]
    oracle = _trl([row.tolist() + [2] for row in rows], capacity)
    got = batch._pack([memoryview(r) for r in rows], 2, capacity)
    assert got.equals(oracle, check_metadata=True)


def test_repeated_indices_and_rejections_precede_packing_boundaries():
    docs = [None, "", *(str(i) for i in range(1001))]
    indices = [0, 2, 1, *range(1002, -1, -1), 4]
    data = Dataset.from_dict({"doc": docs}).select(indices)
    kept = [docs[i] for i in indices if docs[i]]
    assert [a.to_pylist() for a in batch._groups(data, "doc")] == [kept[:1000], kept[1000:]]


def _tiny(extra=()):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {key: i for i, key in enumerate([*alphabet, "[EOS]", *extra])}
    core = Tokenizer(models.BPE(vocab, [], ignore_merges=True))
    core.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(batch._TEKKEN_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return TokenizersBackend(tokenizer_object=core, eos_token="[EOS]")


def test_unsupported_vocabulary_and_missing_backend_fall_back():
    # A raw Greek beta in the BPE vocabulary can shadow the two bytes emitted by ByteLevel.
    assert batch._encoder(_tiny(["β"])) is None
    tokenizer = _tiny()
    with patch.object(batch, "ak", None):
        assert batch._encoder(tokenizer) is None
    with patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError):
        assert batch._encoder(tokenizer) is None


@pytest.fixture
def native_backend():
    pytest.importorskip("awkward")
    pytest.importorskip("gigatoken")
    versions = (
        metadata.version("gigatoken"),
        metadata.version("tokenizers"),
        pa.__version__,
        unicodedata.unidata_version,
    )
    if versions != ("0.9.0", "0.23.1", "24.0.0", "15.0.0"):
        pytest.skip("The ordered encoder delegates to the standard HF path on this installation.")


@pytest.mark.parametrize("model", [None, MISTRAL3_119B_MOE, NEMOTRON_3_5_LIGHTNING])
def test_scratch_bake_routes_disputed_text_to_hf_and_preserves_order(model, tmp_path, native_backend):
    tokenizer = _tiny() if model is None else load_cached_tokenizer(model)
    config = PreprocessingConfig(
        model_name_or_path=model or "local", mode="text", pack_sequences=True, max_length=17, num_proc=2
    )
    known = ["x", "x    \n", "aβ", tokenizer.eos_token, "a " * 40, "e\u0301"]
    disputed = ["a\u0295A", " \U00011de0"]
    texts = [None, *known[:3], disputed[0], "", *known[3:], disputed[1]]
    source = Dataset.from_dict({"text": texts})
    stock = build_text_row_processor(tokenizer, config.max_length, truncate=False)
    expected = _trl([stock({"text": t})["input_ids"] for t in texts if t], config.max_length)
    with (
        maps.scratch_dataset_maps(str(tmp_path / "bake")),
        patch.object(batch, "_encode", wraps=batch._encode) as encode,
    ):
        actual = batch.packed_text(source, tokenizer, config, "train")
        assert actual is not None
        assert encode.call_args.args[0].to_pylist() == known
        assert actual.to_dict() == expected.to_pydict()
    assert not (tmp_path / "bake").exists()


@pytest.mark.parametrize(("cpus", "workers", "native"), [(1, 1, False), (3, 2, False), (2, 2, None), (2, 5, None)])
def test_native_pool_respects_process_budget(cpus, workers, native, tmp_path, native_backend):
    config = PreprocessingConfig(model_name_or_path="local", mode="text", pack_sequences=True, num_proc=workers)
    data = Dataset.from_dict({"text": ["x"]})
    with (
        maps.scratch_dataset_maps(str(tmp_path / "bake")),
        patch.object(batch, "available_cpu_count", return_value=cpus),
        patch.object(batch, "_encode", wraps=batch._encode) as encode,
    ):
        assert batch.packed_text(data, _tiny(), config, "train") is not None
        assert encode.call_args.args[2] is native


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
