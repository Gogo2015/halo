"""Fast native Rust tokenization and exact-BFD sequence packing for raw-text datasets.

Eliminates per-row Python dispatch, dead ``attention_mask`` materialization before packing,
multi-pass Arrow temp-file rewrites, and multiprocessing fork/pickle overhead while preserving
bit-for-bit identical token IDs, rejection semantics, and 1,000-row TRL BFD packing output.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers import Tokenizer as RustTokenizer
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

    from halo.data.preprocessed.metadata import PreprocessingConfig

logger = logging.getLogger(__name__)

# Matches ``Dataset.map``'s default batch_size (1000) used by TRL's ``pack_dataset`` and ``coordinated_pack``.
PACK_BATCH_ROWS = 1000
_INT32_MAX = (1 << 31) - 1


def supports_fast_text_tokenization(dataset: Dataset, tokenizer: PreTrainedTokenizer, text_field: str) -> bool:
    """True when ``tokenizer`` can run ``backend_tokenizer.encode_batch_fast`` directly over ``text_field``."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return False
    if not getattr(tokenizer, "is_fast", False):
        return False
    if getattr(tokenizer, "backend_tokenizer", None) is None:
        return False
    # Custom wrappers or test doubles overriding __call__ keep the standard per-row path.
    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
        return False
    if getattr(tokenizer, "split_special_tokens", False):
        return False
    if text_field not in dataset.column_names:
        return False
    col_type = dataset.data.schema.field(text_field).type
    return pa.types.is_string(col_type) or pa.types.is_large_string(col_type)


@contextmanager
def _disable_rust_rayon_parallelism():
    """Run Rust encodes serially inside each Python worker thread so threads never oversubscribe pinned CPUs."""
    previous = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous


def _get_clean_backend(tokenizer: PreTrainedTokenizer):
    """Return a Rust ``Tokenizer`` with padding and truncation off, cloning once only if needed.

    ``Tokenizer.encode_batch_fast`` takes ``&self`` in Rust and releases the GIL, so one
    immutable instance is safely shared across worker threads without duplicating the vocab.
    """
    backend = tokenizer.backend_tokenizer
    if backend.padding is None and backend.truncation is None:
        return backend
    cloned = RustTokenizer.from_str(backend.to_str())
    cloned.no_padding()
    cloned.no_truncation()
    return cloned


def _extract_non_empty_texts(dataset: Dataset, text_field: str) -> tuple[list[str], int]:
    """Return ``(non_empty_strings, original_row_count)`` using vectorized Arrow string filtering."""
    original_len = len(dataset)
    if original_len == 0:
        return [], 0
    col = dataset.data.column(text_field)
    valid_mask = pc.and_(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
    filtered = pc.filter(col, valid_mask)
    return filtered.to_pylist(), original_len


def _check_and_report_rejections(
    original_len: int,
    filtered_len: int,
    config: PreprocessingConfig,
    split_name: str,
) -> None:
    """Match ``_drop_rejected_rows`` error and logging semantics exactly."""
    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )
    report_rejected_rows(
        original_len,
        filtered_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )


def _encode_chunk_to_flat_int32(
    backend,
    texts: list[str],
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode ``texts`` with Rust ``encode_batch_fast`` into contiguous int32 IDs + per-doc lengths.

    Returns ``(flat_ids, lengths, post_empty_count)`` where ``post_empty_count`` counts texts that
    encoded to zero tokens (possible only when ``append_eos`` is False or ``eos_id`` is None).
    """
    encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    flat: list[int] = []
    lengths: list[int] = []
    post_empty = 0

    if add_eos:
        if cap is None:
            for enc in encodings:
                ids = enc.ids
                flat.extend(ids)
                flat.append(eos_id)
                lengths.append(len(ids) + 1)
        else:
            for enc in encodings:
                ids = enc.ids
                if len(ids) > cap:
                    ids = ids[:cap]
                flat.extend(ids)
                flat.append(eos_id)
                lengths.append(len(ids) + 1)
    else:
        if cap is None:
            for enc in encodings:
                ids = enc.ids
                n = len(ids)
                if n == 0:
                    post_empty += 1
                    continue
                flat.extend(ids)
                lengths.append(n)
        else:
            for enc in encodings:
                ids = enc.ids
                if len(ids) > cap:
                    ids = ids[:cap]
                n = len(ids)
                if n == 0:
                    post_empty += 1
                    continue
                flat.extend(ids)
                lengths.append(n)

    return np.asarray(flat, dtype=np.int32), np.asarray(lengths, dtype=np.int32), post_empty


def _bfd_assign_bins(lengths: np.ndarray, seq_length: int) -> list[list[int]]:
    """Exact TRL Best-Fit-Decreasing bin assignment using a Python bitmask for O(1) best-fit lookup.

    Produces the exact same bin list and per-bin fragment order as ``trl.data_utils._pack_bfd``:
    fragments are sorted descending by length (stable on ties, preserving ascending original index),
    and each fragment goes into the oldest open bin (FIFO deque) with the smallest remaining
    capacity >= fragment length, or opens a new bin if none fits.
    """
    if len(lengths) == 0:
        return []

    # Match Arrow ``pc.make_struct(lengths, ids).sort("descending", by=0)``: stable descending by length.
    order = np.argsort(-lengths, kind="stable")
    sorted_lens = lengths[order].tolist()
    sorted_ids = order.tolist()

    # Bit ``s`` is 1 iff a bin with remaining space ``s`` exists; bit ``seq_length`` is always 1.
    avail_mask = 1 << seq_length
    space_to_bin: dict[int, deque[list[int]]] = defaultdict(deque)
    bins: list[list[int]] = []

    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        shifted = avail_mask >> length
        lsb = shifted & -shifted
        space = length + lsb.bit_length() - 1

        if space < seq_length:
            bucket = space_to_bin[space]
            bin_ids = bucket.popleft()
            if not bucket:
                avail_mask &= ~(1 << space)
        else:
            bin_ids = []
            bins.append(bin_ids)

        bin_ids.append(idx)
        rem = space - length
        space_to_bin[rem].append(bin_ids)
        if rem > 0:
            avail_mask |= 1 << rem

    return bins


def _fragment_spans(
    doc_offsets: np.ndarray,
    doc_lengths: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(frag_starts, frag_lengths)`` without copying token payloads."""
    non_empty = doc_lengths > 0
    if not np.all(non_empty):
        starts = doc_offsets[:-1][non_empty]
        lens = doc_lengths[non_empty]
    else:
        starts = doc_offsets[:-1]
        lens = doc_lengths

    if len(lens) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if on_seq_length_overflow == "truncate":
        return starts.astype(np.int64, copy=False), np.minimum(lens, seq_length).astype(np.int64, copy=False)

    if on_seq_length_overflow == "split":
        if int(lens.max()) <= seq_length:
            return starts.astype(np.int64, copy=False), lens.astype(np.int64, copy=False)
        num_frags = (lens + (seq_length - 1)) // seq_length
        total_frags = int(num_frags.sum())
        frag_starts = np.empty(total_frags, dtype=np.int64)
        frag_lens = np.empty(total_frags, dtype=np.int64)
        pos = 0
        for s, length, k in zip(starts.tolist(), lens.tolist(), num_frags.tolist(), strict=True):
            if k == 1:
                frag_starts[pos] = s
                frag_lens[pos] = length
                pos += 1
            else:
                rem = length
                cur = s
                while rem > seq_length:
                    frag_starts[pos] = cur
                    frag_lens[pos] = seq_length
                    cur += seq_length
                    rem -= seq_length
                    pos += 1
                frag_starts[pos] = cur
                frag_lens[pos] = rem
                pos += 1
        return frag_starts, frag_lens

    raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")


def _pack_flat_int32_batch(
    flat_ids: np.ndarray,
    lengths: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.RecordBatch:
    """Pack one batch of flat int32 documents into a PyArrow RecordBatch ``(input_ids, seq_lengths)``."""
    doc_offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    doc_offsets[0] = 0
    np.cumsum(lengths, out=doc_offsets[1:])

    frag_starts, frag_lens = _fragment_spans(doc_offsets, lengths, seq_length, on_seq_length_overflow)
    bins = _bfd_assign_bins(frag_lens, seq_length)
    if not bins:
        empty_list = pa.array([], type=pa.list_(pa.int32()))
        return pa.RecordBatch.from_arrays([empty_list, empty_list], names=["input_ids", "seq_lengths"])

    num_bins = len(bins)
    num_frags = len(frag_lens)
    total_tokens = int(frag_lens.sum())

    packed_ids = np.empty(total_tokens, dtype=flat_ids.dtype)
    packed_seq_lens = np.empty(num_frags, dtype=np.int32)
    bin_tok_offsets = np.empty(num_bins + 1, dtype=np.int32 if total_tokens <= _INT32_MAX else np.int64)
    bin_doc_offsets = np.empty(num_bins + 1, dtype=np.int32)
    bin_tok_offsets[0] = 0
    bin_doc_offsets[0] = 0

    starts_list = frag_starts.tolist()
    lens_list = frag_lens.tolist()
    tok_pos = 0
    doc_pos = 0
    for b_idx, bin_ids in enumerate(bins, 1):
        for fid in bin_ids:
            s = starts_list[fid]
            n = lens_list[fid]
            packed_ids[tok_pos : tok_pos + n] = flat_ids[s : s + n]
            packed_seq_lens[doc_pos] = n
            tok_pos += n
            doc_pos += 1
        bin_tok_offsets[b_idx] = tok_pos
        bin_doc_offsets[b_idx] = doc_pos

    list_cls = pa.ListArray if total_tokens <= _INT32_MAX else pa.LargeListArray
    ids_col = list_cls.from_arrays(pa.array(bin_tok_offsets), pa.array(packed_ids))
    seq_lens_col = pa.ListArray.from_arrays(pa.array(bin_doc_offsets), pa.array(packed_seq_lens))
    return pa.RecordBatch.from_arrays([ids_col, seq_lens_col], names=["input_ids", "seq_lengths"])


def fast_pack_bfd(
    examples: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.Table:
    """Drop-in exact replacement for ``trl.data_utils._pack_bfd`` over an Arrow Table.

    Preserves exact column names, value dtypes, list offset widths, and row/bin ordering.
    """
    combined = examples.combine_chunks()
    columns = [column.chunks[0] for column in combined.columns]
    if not columns:
        raise AssertionError("fast_pack_bfd requires at least one column")
    for col in columns:
        if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
            raise ValueError(f"Column must be list or large_list for packing, got {col.type}")

    col0 = columns[0]
    offsets0 = col0.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    doc_lengths = np.diff(offsets0)
    # Relative offsets into each column's flat values buffer (respecting any slice offset on the ListArray).
    base_offset0 = int(offsets0[0])
    rel_offsets = offsets0 - base_offset0
    frag_starts, frag_lens = _fragment_spans(rel_offsets, doc_lengths, seq_length, on_seq_length_overflow)
    bins = _bfd_assign_bins(frag_lens, seq_length)

    if not bins:
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_lens = pa.array([], type=pa.list_(pa.int32()))
        return pa.Table.from_arrays(empty_cols + [empty_lens], names=combined.column_names + ["seq_lengths"])

    num_bins = len(bins)
    num_frags = len(frag_lens)
    total_tokens = int(frag_lens.sum())

    packed_seq_lens = np.empty(num_frags, dtype=np.int32)
    bin_tok_offsets = np.empty(num_bins + 1, dtype=np.int64)
    bin_doc_offsets = np.empty(num_bins + 1, dtype=np.int32)
    bin_tok_offsets[0] = 0
    bin_doc_offsets[0] = 0

    flat_order = [fid for bin_ids in bins for fid in bin_ids]
    starts_list = frag_starts.tolist()
    lens_list = frag_lens.tolist()

    tok_pos = 0
    doc_pos = 0
    for b_idx, bin_ids in enumerate(bins, 1):
        for fid in bin_ids:
            n = lens_list[fid]
            packed_seq_lens[doc_pos] = n
            tok_pos += n
            doc_pos += 1
        bin_tok_offsets[b_idx] = tok_pos
        bin_doc_offsets[b_idx] = doc_pos

    out_columns: list[pa.Array] = []
    for col in columns:
        col_offsets = col.offsets.to_numpy(zero_copy_only=False)
        col_base = int(col_offsets[0])
        col_end = int(col_offsets[-1])
        vals = col.values.slice(col_base, col_end - col_base).to_numpy(zero_copy_only=False)
        out_vals = np.empty(total_tokens, dtype=vals.dtype)
        pos = 0
        for fid in flat_order:
            s = starts_list[fid]
            n = lens_list[fid]
            out_vals[pos : pos + n] = vals[s : s + n]
            pos += n
        offset_dtype = col.offsets.type.to_pandas_dtype()
        out_col = type(col).from_arrays(bin_tok_offsets.astype(offset_dtype), pa.array(out_vals, type=col.type.value_type))
        out_columns.append(out_col)

    lengths_col = pa.ListArray.from_arrays(pa.array(bin_doc_offsets), pa.array(packed_seq_lens))
    return pa.Table.from_arrays(out_columns + [lengths_col], names=combined.column_names + ["seq_lengths"])


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset:
    """Fast threaded Rust tokenization for ``mode='text'``, returning ``input_ids`` (and ``attention_mask`` if unpacked)."""
    texts, original_len = _extract_non_empty_texts(dataset, config.text_field)
    if original_len == 0:
        empty_cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if not config.pack_sequences:
            empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return Dataset(pa.Table.from_pydict(empty_cols))

    if not texts:
        _check_and_report_rejections(original_len, 0, config, split_name)

    eos_id = tokenizer.eos_token_id
    truncate = not config.pack_sequences
    include_mask = not config.pack_sequences
    workers = max(1, min(num_proc, (len(texts) + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS))
    chunks = [texts[i : i + PACK_BATCH_ROWS] for i in range(0, len(texts), PACK_BATCH_ROWS)]

    with _disable_rust_rayon_parallelism():
        backend = _get_clean_backend(tokenizer)

        def _run_chunk(chunk_texts: list[str]) -> tuple[pa.RecordBatch, int]:
            flat_ids, lengths, post_empty = _encode_chunk_to_flat_int32(
                backend,
                chunk_texts,
                eos_id=eos_id,
                append_eos=config.append_eos,
                truncate=truncate,
                max_length=config.max_length,
            )
            offsets = np.empty(len(lengths) + 1, dtype=np.int32)
            offsets[0] = 0
            np.cumsum(lengths, out=offsets[1:])
            offsets_arr = pa.array(offsets)
            ids_col = pa.ListArray.from_arrays(offsets_arr, pa.array(flat_ids))
            if include_mask:
                mask_col = pa.ListArray.from_arrays(offsets_arr, pa.array(np.ones(len(flat_ids), dtype=np.int8)))
                batch = pa.RecordBatch.from_arrays([ids_col, mask_col], names=["input_ids", "attention_mask"])
            else:
                batch = pa.RecordBatch.from_arrays([ids_col], names=["input_ids"])
            return batch, post_empty

        if workers == 1:
            results = [_run_chunk(c) for c in chunks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_chunk, chunks))

    batches = [b for b, _ in results if b.num_rows > 0]
    post_empty_total = sum(e for _, e in results)
    filtered_len = len(texts) - post_empty_total
    _check_and_report_rejections(original_len, filtered_len, config, split_name)

    if not batches:
        empty_cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_mask:
            empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return Dataset(pa.Table.from_pydict(empty_cols))
    return Dataset(pa.Table.from_batches(batches))


def fast_tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset:
    """Fused L3-hot threaded Rust tokenization + exact 1,000-row BFD packing for ``mode='text'``.

    When ``append_eos`` adds a non-None EOS ID, every non-empty text yields >= 1 token, so each
    1,000-row slice of non-empty texts matches ``coordinated_pack``'s exact batch boundaries and
    is packed immediately inside the same worker thread. If any chunk drops post-tokenization
    empty rows (``append_eos=False``), we re-slice across exact 1,000-row boundaries so output
    remains bit-for-bit identical to separate tokenize -> filter -> pack.
    """
    logger.info(f"[tokenizing and packing {split_name}] Main (rank 0)...")
    texts, original_len = _extract_non_empty_texts(dataset, config.text_field)
    if original_len == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    if not texts:
        _check_and_report_rejections(original_len, 0, config, split_name)

    eos_id = tokenizer.eos_token_id
    overflow: Literal["truncate", "split"] = "split" if config.packing_strategy == "bfd_split" else "truncate"
    chunks = [texts[i : i + PACK_BATCH_ROWS] for i in range(0, len(texts), PACK_BATCH_ROWS)]
    workers = max(1, min(num_proc, len(chunks)))
    guaranteed_non_empty = config.append_eos and eos_id is not None

    with _disable_rust_rayon_parallelism():
        backend = _get_clean_backend(tokenizer)

        if guaranteed_non_empty:
            def _run_fused(chunk_texts: list[str]) -> pa.RecordBatch:
                flat_ids, lengths, _ = _encode_chunk_to_flat_int32(
                    backend,
                    chunk_texts,
                    eos_id=eos_id,
                    append_eos=True,
                    truncate=False,
                    max_length=config.max_length,
                )
                return _pack_flat_int32_batch(flat_ids, lengths, config.max_length, overflow)

            if workers == 1:
                packed_batches = [_run_fused(c) for c in chunks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    packed_batches = list(pool.map(_run_fused, chunks))

            _check_and_report_rejections(original_len, len(texts), config, split_name)
        else:
            def _run_encode_only(chunk_texts: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
                return _encode_chunk_to_flat_int32(
                    backend,
                    chunk_texts,
                    eos_id=eos_id,
                    append_eos=config.append_eos,
                    truncate=False,
                    max_length=config.max_length,
                )

            if workers == 1:
                encoded = [_run_encode_only(c) for c in chunks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    encoded = list(pool.map(_run_encode_only, chunks))

            post_empty_total = sum(e for _, _, e in encoded)
            filtered_len = len(texts) - post_empty_total
            _check_and_report_rejections(original_len, filtered_len, config, split_name)

            if post_empty_total == 0:
                pack_inputs = [(f, lens) for f, lens, _ in encoded]
            else:
                all_ids = np.concatenate([f for f, _, _ in encoded if len(f) > 0])
                all_lens = np.concatenate([lens for _, lens, _ in encoded if len(lens) > 0])
                doc_offs = np.empty(len(all_lens) + 1, dtype=np.int64)
                doc_offs[0] = 0
                np.cumsum(all_lens, out=doc_offs[1:])
                pack_inputs = [
                    (all_ids[int(doc_offs[s]) : int(doc_offs[min(s + PACK_BATCH_ROWS, len(all_lens))])], all_lens[s : s + PACK_BATCH_ROWS])
                    for s in range(0, len(all_lens), PACK_BATCH_ROWS)
                ]

            def _run_pack(pair: tuple[np.ndarray, np.ndarray]) -> pa.RecordBatch:
                return _pack_flat_int32_batch(pair[0], pair[1], config.max_length, overflow)

            if workers == 1:
                packed_batches = [_run_pack(p) for p in pack_inputs]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    packed_batches = list(pool.map(_run_pack, pack_inputs))

    packed_batches = [b for b in packed_batches if b.num_rows > 0]
    logger.info(f"[tokenizing and packing {split_name}] Main (rank 0) completed")
    if not packed_batches:
        empty_list = pa.array([], type=pa.list_(pa.int32()))
        return Dataset(pa.Table.from_pydict({"input_ids": empty_list, "seq_lengths": empty_list}))
    return Dataset(pa.Table.from_batches(packed_batches))
