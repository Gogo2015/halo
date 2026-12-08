"""Bit-for-bit parity tests for fast native Rust text tokenization and exact-BFD packing."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.fast_text_pack import (
    PACK_BATCH_ROWS,
    _pack_raw_span_batch_with_eos,
    fast_pack_bfd,
    fast_tokenize_and_pack_text_dataset,
    fast_tokenize_text_dataset,
)
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig


def _build_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<eos>": 1}
    for idx in range(2, 200):
        vocab[f"tok{idx}"] = idx
    rust_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    rust_tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=rust_tok, unk_token="<unk>", eos_token="<eos>")


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_fast_pack_bfd_matches_trl_bit_for_bit(overflow: str) -> None:
    """Exact parity on random lengths with ties, empty rows, and overflow rows."""
    rng = np.random.default_rng(123)
    seq_length = 32
    # Mix empty docs, repeated lengths (ties!), medium docs, and >2x overflow docs.
    lengths = np.concatenate(
        [
            np.array([0, 0, 16, 16, 16, 32, 32, 65, 65, 1, 1, 1], dtype=np.int64),
            rng.integers(0, 80, size=PACK_BATCH_ROWS - 12),
        ]
    )
    input_ids = [rng.integers(2, 199, size=int(n)).tolist() for n in lengths]
    labels = [rng.integers(-100, 199, size=int(n)).tolist() for n in lengths]
    table = pa.table({"input_ids": input_ids, "labels": labels})

    ref = _pack_bfd(table, seq_length, on_seq_length_overflow=overflow)
    got = fast_pack_bfd(table, seq_length, on_seq_length_overflow=overflow)

    assert got.column_names == ref.column_names
    assert got.schema == ref.schema
    assert got.to_pydict() == ref.to_pydict()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_fast_tokenize_and_pack_matches_reference_across_batches(strategy: str, append_eos: bool) -> None:
    """Parity across >2 batches (2,345 rows) with None/empty rejections shifting batch boundaries."""
    tok = _build_fast_tokenizer()
    rng = np.random.default_rng(42)
    rows: list[str | None] = []
    for i in range(2_345):
        if i % 73 == 0:
            rows.append("")
        elif i % 113 == 0:
            rows.append(None)
        else:
            n = int(rng.integers(1, 50))
            rows.append(" ".join(f"tok{int(v)}" for v in rng.integers(2, 199, size=n)))

    dataset = Dataset.from_dict({"text": rows})
    seq_length = 32
    config = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=seq_length,
        append_eos=append_eos,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=4,
    )

    # Reference: per-row build_text_row_processor -> is_valid_example -> TRL _pack_bfd per 1,000 rows.
    proc = build_text_row_processor(tok, seq_length, text_field="text", append_eos=append_eos, truncate=False)
    ref_ids = []
    for t in rows:
        out = proc({"text": t})
        if is_valid_example(out):
            ref_ids.append(out["input_ids"])
    overflow = "split" if strategy == "bfd_split" else "truncate"
    ref_tables = [
        _pack_bfd(pa.table({"input_ids": ref_ids[s : s + PACK_BATCH_ROWS]}), seq_length, on_seq_length_overflow=overflow)
        for s in range(0, len(ref_ids), PACK_BATCH_ROWS)
    ]
    ref_table = pa.concat_tables(ref_tables)

    got = fast_tokenize_and_pack_text_dataset(dataset, tok, config, "train", num_proc=4)
    assert got["input_ids"] == ref_table["input_ids"].to_pylist()
    assert got["seq_lengths"] == ref_table["seq_lengths"].to_pylist()


def test_fast_tokenize_text_dataset_unpacked_and_all_rejected() -> None:
    """Unpacked mode truncates with EOS slot reserved, emits attention_mask, and refuses all-empty splits."""
    tok = _build_fast_tokenizer()
    texts = ["tok2 tok3 tok4 tok5 tok6", "", None, "tok7"]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=4,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )
    got = fast_tokenize_text_dataset(dataset, tok, config, "train", num_proc=2)
    assert got["input_ids"] == [[2, 3, 4, 1], [7, 1]]
    assert got["attention_mask"] == [[1, 1, 1, 1], [1, 1]]

    all_empty = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        fast_tokenize_text_dataset(all_empty, tok, config, "train", num_proc=2)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_pack_raw_span_batch_with_eos_exact_boundary_parity(overflow: str, append_eos: bool) -> None:
    """Fused raw-span EOS packing matches append-then-_pack_bfd on exact seq_length boundaries."""
    seq_length = 8
    eos_id = 1
    raw_docs = [
        [2, 3, 4],  # raw_len < seq_length - 1
        [5, 6, 7, 8, 9, 10, 11],  # raw_len == seq_length - 1 (EOS lands on last slot)
        [12, 13, 14, 15, 16, 17, 18, 19],  # raw_len == seq_length (truncate drops EOS; split puts EOS in chunk 2)
        [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],  # raw_len > seq_length
        [],  # empty raw doc (becomes [eos_id] if append_eos else dropped)
    ]
    flat = np.asarray([t for d in raw_docs for t in d], dtype=np.int32)
    lens = np.asarray([len(d) for d in raw_docs], dtype=np.int64)
    starts = np.zeros(len(raw_docs), dtype=np.int64)
    if len(lens) > 1:
        np.cumsum(lens[:-1], out=starts[1:])

    got = _pack_raw_span_batch_with_eos(flat, starts, lens, seq_length, overflow, eos_id, append_eos)
    ref_docs = [d + [eos_id] for d in raw_docs] if append_eos else [d for d in raw_docs if d]
    ref = _pack_bfd(pa.table({"input_ids": ref_docs}), seq_length, on_seq_length_overflow=overflow)

    assert got.to_pydict()["input_ids"] == ref.to_pydict()["input_ids"]
    assert got.to_pydict()["seq_lengths"] == ref.to_pydict()["seq_lengths"]


def test_gigatoken_zero_copy_bpe_matches_hf_bit_for_bit(monkeypatch) -> None:
    """When gigatoken is installed and verified on a ByteLevel BPE tokenizer, outputs match HF fallback bit for bit."""
    pytest.importorskip("gigatoken")
    rust_tok = Tokenizer(BPE())
    rust_tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(vocab_size=320, special_tokens=["<unk>", "<eos>"], initial_alphabet=ByteLevel.alphabet())
    corpus = [
        "The quick brown fox jumps over the lazy dog 12345.",
        "def f(x):\n\treturn x * 2  # comment",
        "Distributed log processing on Hopper and Blackwell GPUs.",
    ] * 120
    rust_tok.train_from_iterator(corpus, trainer=trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=rust_tok, unk_token="<unk>", eos_token="<eos>")
    ds = Dataset.from_dict({"text": corpus})
    cfg = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=24,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    with monkeypatch.context() as m:
        m.setenv("HALO_FAST_TEXT_GIGATOKEN", "0")
        hf_tok = fast_tokenize_text_dataset(ds, tok, cfg, "train", num_proc=2)
        hf_pack = fast_tokenize_and_pack_text_dataset(ds, tok, cfg, "train", num_proc=2)

    with monkeypatch.context() as m:
        m.setenv("HALO_FAST_TEXT_GIGATOKEN", "1")
        gt_tok = fast_tokenize_text_dataset(ds, tok, cfg, "train", num_proc=2)
        gt_pack = fast_tokenize_and_pack_text_dataset(ds, tok, cfg, "train", num_proc=2)

    assert gt_tok["input_ids"] == hf_tok["input_ids"]
    assert gt_pack["input_ids"] == hf_pack["input_ids"]
    assert gt_pack["seq_lengths"] == hf_pack["seq_lengths"]
