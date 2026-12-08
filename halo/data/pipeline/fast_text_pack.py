"""Fast native Rust tokenization and exact-BFD sequence packing for raw-text datasets.

Eliminates per-row Python dispatch, dead ``attention_mask`` materialization before packing,
multi-pass Arrow temp-file rewrites, and multiprocessing fork/pickle overhead while preserving
bit-for-bit identical token IDs, rejection semantics, and 1,000-row TRL BFD packing output.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable
from tokenizers import Tokenizer as RustTokenizer
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, _equivalence_probes

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None
    gigatoken = None

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

    from halo.data.preprocessed.metadata import PreprocessingConfig

logger = logging.getLogger(__name__)

# Matches ``Dataset.map``'s default batch_size (1000) used by TRL's ``pack_dataset`` and ``coordinated_pack``.
PACK_BATCH_ROWS = 1000
_INT32_MAX = (1 << 31) - 1


def _unwrap_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    """Return the underlying HF tokenizer when wrapped in :class:`GigatokenTokenizerProxy`."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer._wrapped
    return tokenizer


def supports_fast_text_tokenization(dataset: Dataset, tokenizer: PreTrainedTokenizer, text_field: str) -> bool:
    """True when ``tokenizer`` can run bulk native Rust encoding directly over ``text_field``."""
    is_gt_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = _unwrap_tokenizer(tokenizer)
    if is_gt_proxy:
        if gigatoken is None or ak is None:
            return False
    else:
        if not getattr(base_tok, "is_fast", False):
            return False
        if getattr(base_tok, "backend_tokenizer", None) is None:
            return False
        # Custom wrappers or test doubles overriding __call__ keep the standard per-row path.
        if type(base_tok).__call__ is not PreTrainedTokenizerBase.__call__:
            return False
    if getattr(base_tok, "split_special_tokens", False):
        return False
    if text_field not in dataset.column_names:
        return False
    col_type = dataset.data.schema.field(text_field).type
    return pa.types.is_string(col_type) or pa.types.is_large_string(col_type)


@contextmanager
def _disable_rust_rayon_parallelism():
    """Run HF Rust encodes serially inside each Python worker thread so threads never oversubscribe pinned CPUs."""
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
    backend = _unwrap_tokenizer(tokenizer).backend_tokenizer
    if backend.padding is None and backend.truncation is None:
        return backend
    cloned = RustTokenizer.from_str(backend.to_str())
    cloned.no_padding()
    cloned.no_truncation()
    return cloned


def _try_build_verified_gigatoken(tokenizer: PreTrainedTokenizer) -> Any | None:
    """Return a gigatoken bulk encoder verified bit-for-bit against ``tokenizer``, or None to fall back to HF."""
    if gigatoken is None or ak is None:
        return None
    if os.environ.get("HALO_FAST_TEXT_GIGATOKEN", "1") == "0":
        return None

    is_gt_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = _unwrap_tokenizer(tokenizer)

    try:
        if is_gt_proxy and getattr(tokenizer, "_compat", None) is not None:
            inner = getattr(tokenizer._compat, "_tokenizer", None)
            if inner is not None:
                return inner
        gt = gigatoken.Tokenizer(base_tok)
    except Exception as exc:
        logger.debug("Fast text gigatoken unavailable for %s (%s); using HF backend.", getattr(base_tok, "name_or_path", ""), exc)
        return None

    if is_gt_proxy:
        return gt

    # Verify exact add_special_tokens=False parity on Halo's equivalence probes before bulk encoding.
    try:
        probes = _equivalence_probes(base_tok)
        clean_backend = _get_clean_backend(base_tok)
        expected = [enc.ids for enc in clean_backend.encode_batch_fast(probes, add_special_tokens=False)]
        actual = gt.encode_batch_list(probes, parallel=False)
        if expected != actual:
            logger.debug("Fast text gigatoken probe mismatch for %s; falling back to HF backend.", getattr(base_tok, "name_or_path", ""))
            return None
    except Exception as exc:
        logger.debug("Fast text gigatoken probe check failed (%s); falling back to HF backend.", exc)
        return None

    return gt


def _extract_non_empty_arrow_col(dataset: Dataset, text_field: str) -> tuple[pa.ChunkedArray, int]:
    """Return ``(non_empty_string_column, original_row_count)`` avoiding a full copy when all rows are valid."""
    original_len = len(dataset)
    if original_len == 0:
        return pa.chunked_array([], type=pa.string()), 0
    col = dataset.data.column(text_field)
    if col.null_count == 0 and bool(pc.all(pc.greater(pc.binary_length(col), 0)).as_py()):
        return col, original_len
    valid_mask = pc.and_(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
    return pc.filter(col, valid_mask), original_len


def _arrow_string_col_to_ak(col: pa.ChunkedArray) -> Any:
    """Zero-copy conversion of a non-null Arrow string column to a non-nullable Awkward string array."""
    comb = col.combine_chunks()
    n = len(comb)
    if n == 0:
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(np.zeros(1, dtype=np.int64)),
                ak.contents.NumpyArray(np.empty(0, dtype=np.uint8), parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
    off_dtype = np.int64 if pa.types.is_large_string(comb.type) else np.int32
    buffers = comb.buffers()
    str_offs = np.frombuffer(buffers[1], dtype=off_dtype)[comb.offset : comb.offset + n + 1]
    data_np = np.empty(0, dtype=np.uint8) if buffers[2] is None else np.frombuffer(buffers[2], dtype=np.uint8)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(str_offs.astype(np.int64, copy=False)),
            ak.contents.NumpyArray(data_np, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _encode_arrow_col_gigatoken(
    gt: Any,
    col: pa.ChunkedArray,
    *,
    num_proc: int,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bulk-encode an Arrow string column via gigatoken into zero-copy ``(doc_offsets[int64], flat_ids[int32|int64])``."""
    ak_texts = _arrow_string_col_to_ak(col)
    gt_ak = gt.encode_batch(ak_texts, parallel=num_proc > 1)
    arr = ak.to_arrow(gt_ak, extensionarray=False)
    comb = arr.combine_chunks() if hasattr(arr, "combine_chunks") else arr
    offsets = comb.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    vals = comb.values.to_numpy(zero_copy_only=False)
    if vals.dtype == np.uint32 and vocab_size <= _INT32_MAX:
        flat_ids = vals.view(np.int32)
    else:
        flat_ids = vals.astype(np.int32 if vocab_size <= _INT32_MAX else np.int64, copy=False)
    return offsets, flat_ids


def _fast_output_fingerprint(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    tag: str,
    num_rows: int,
) -> str:
    """Deterministic lightweight fingerprint skipping full-table MD5 hashing inside ``Dataset.__init__``."""
    base_tok = _unwrap_tokenizer(tokenizer)
    key = (
        f"fast_text:{tag}:{dataset._fingerprint}:{getattr(base_tok, 'name_or_path', '')}:"
        f"{len(base_tok)}:{base_tok.eos_token_id}:{config.text_field}:{config.append_eos}:"
        f"{config.pack_sequences}:{config.packing_strategy}:{config.max_length}:{split_name}:{num_rows}"
    )
    return hashlib.md5(key.encode()).hexdigest()


def _wrap_table_fast(table: pa.Table, fingerprint: str) -> Dataset:
    return Dataset(InMemoryTable(table), fingerprint=fingerprint)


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
    """Encode ``texts`` with HF Rust ``encode_batch_fast`` into contiguous int32 IDs + per-doc lengths."""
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

    order = np.argsort(-lengths, kind="stable")
    sorted_lens = lengths[order].tolist()
    sorted_ids = order.tolist()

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


def _fragment_spans_with_eos(
    raw_starts: np.ndarray,
    raw_lengths: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"],
    add_eos: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(raw_frag_starts, frag_lengths, frag_ends_with_eos)`` directly over un-appended raw tokens."""
    eff_lengths = raw_lengths + 1 if add_eos else raw_lengths
    non_empty = eff_lengths > 0
    if not np.all(non_empty):
        r_starts = raw_starts[non_empty]
        eff_lens = eff_lengths[non_empty]
    else:
        r_starts = raw_starts
        eff_lens = eff_lengths

    if len(eff_lens) == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        return empty_i64, empty_i64, np.empty(0, dtype=np.bool_)

    if on_seq_length_overflow == "truncate":
        frag_lens = np.minimum(eff_lens, seq_length).astype(np.int64, copy=False)
        has_eos = eff_lens <= seq_length if add_eos else np.zeros(len(eff_lens), dtype=np.bool_)
        return r_starts.astype(np.int64, copy=False), frag_lens, has_eos

    if on_seq_length_overflow == "split":
        if int(eff_lens.max()) <= seq_length:
            has_eos = np.ones(len(eff_lens), dtype=np.bool_) if add_eos else np.zeros(len(eff_lens), dtype=np.bool_)
            return r_starts.astype(np.int64, copy=False), eff_lens.astype(np.int64, copy=False), has_eos
        num_frags = (eff_lens + (seq_length - 1)) // seq_length
        total_frags = int(num_frags.sum())
        frag_starts = np.empty(total_frags, dtype=np.int64)
        frag_lens = np.empty(total_frags, dtype=np.int64)
        has_eos = np.zeros(total_frags, dtype=np.bool_)
        pos = 0
        for s, eff_len, k in zip(r_starts.tolist(), eff_lens.tolist(), num_frags.tolist(), strict=True):
            if k == 1:
                frag_starts[pos] = s
                frag_lens[pos] = eff_len
                has_eos[pos] = add_eos
                pos += 1
            else:
                rem = eff_len
                cur = s
                while rem > seq_length:
                    frag_starts[pos] = cur
                    frag_lens[pos] = seq_length
                    cur += seq_length
                    rem -= seq_length
                    pos += 1
                frag_starts[pos] = cur
                frag_lens[pos] = rem
                has_eos[pos] = add_eos
                pos += 1
        return frag_starts, frag_lens, has_eos

    raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")


def _pack_flat_int32_batch(
    flat_ids: np.ndarray,
    lengths: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.RecordBatch:
    """Pack one batch of flat int32 documents (EOS already included) into ``(input_ids, seq_lengths)``."""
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


def _pack_raw_span_batch_with_eos(
    flat_raw_ids: np.ndarray,
    raw_starts: np.ndarray,
    raw_lengths: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"],
    eos_id: int | None,
    append_eos: bool,
) -> pa.RecordBatch:
    """Single-pass fused EOS-append + exact-BFD pack directly from a shared flat token buffer."""
    add_eos = append_eos and eos_id is not None
    frag_starts, frag_lens, frag_has_eos = _fragment_spans_with_eos(
        raw_starts, raw_lengths, seq_length, on_seq_length_overflow, add_eos
    )
    bins = _bfd_assign_bins(frag_lens, seq_length)
    if not bins:
        empty_list = pa.array([], type=pa.list_(pa.int32()))
        return pa.RecordBatch.from_arrays([empty_list, empty_list], names=["input_ids", "seq_lengths"])

    num_bins = len(bins)
    num_frags = len(frag_lens)
    total_tokens = int(frag_lens.sum())

    packed_ids = np.empty(total_tokens, dtype=flat_raw_ids.dtype)
    packed_seq_lens = np.empty(num_frags, dtype=np.int32)
    bin_tok_offsets = np.empty(num_bins + 1, dtype=np.int32 if total_tokens <= _INT32_MAX else np.int64)
    bin_doc_offsets = np.empty(num_bins + 1, dtype=np.int32)
    bin_tok_offsets[0] = 0
    bin_doc_offsets[0] = 0

    starts_list = frag_starts.tolist()
    lens_list = frag_lens.tolist()
    eos_list = frag_has_eos.tolist()
    tok_pos = 0
    doc_pos = 0
    if add_eos:
        for b_idx, bin_ids in enumerate(bins, 1):
            for fid in bin_ids:
                s = starts_list[fid]
                n = lens_list[fid]
                if eos_list[fid]:
                    rn = n - 1
                    if rn > 0:
                        packed_ids[tok_pos : tok_pos + rn] = flat_raw_ids[s : s + rn]
                    packed_ids[tok_pos + rn] = eos_id
                else:
                    packed_ids[tok_pos : tok_pos + n] = flat_raw_ids[s : s + n]
                packed_seq_lens[doc_pos] = n
                tok_pos += n
                doc_pos += 1
            bin_tok_offsets[b_idx] = tok_pos
            bin_doc_offsets[b_idx] = doc_pos
    else:
        for b_idx, bin_ids in enumerate(bins, 1):
            for fid in bin_ids:
                s = starts_list[fid]
                n = lens_list[fid]
                packed_ids[tok_pos : tok_pos + n] = flat_raw_ids[s : s + n]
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


def _build_tokenized_batch_from_raw(
    flat_raw_ids: np.ndarray,
    raw_starts: np.ndarray,
    raw_lengths: np.ndarray,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    include_mask: bool,
) -> tuple[pa.RecordBatch, int]:
    """Slice one chunk from a flat raw token buffer, optionally truncating and appending EOS."""
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    raw_keep = np.minimum(raw_lengths, cap) if cap is not None else raw_lengths

    if add_eos:
        out_lens = raw_keep + 1
        post_empty = 0
        keep_starts = raw_starts
        keep_raw = raw_keep
    else:
        non_empty = raw_keep > 0
        post_empty = int(len(raw_keep) - int(non_empty.sum()))
        keep_starts = raw_starts[non_empty]
        keep_raw = raw_keep[non_empty]
        out_lens = keep_raw

    n_rows = len(out_lens)
    if n_rows == 0:
        empty_i32 = pa.array([], type=pa.list_(pa.int32()))
        if include_mask:
            empty_i8 = pa.array([], type=pa.list_(pa.int8()))
            return pa.RecordBatch.from_arrays([empty_i32, empty_i8], names=["input_ids", "attention_mask"]), post_empty
        return pa.RecordBatch.from_arrays([empty_i32], names=["input_ids"]), post_empty

    total_tokens = int(out_lens.sum())
    offsets = np.empty(n_rows + 1, dtype=np.int32 if total_tokens <= _INT32_MAX else np.int64)
    offsets[0] = 0
    np.cumsum(out_lens, out=offsets[1:])

    if not add_eos and cap is None and post_empty == 0:
        # Zero-copy slice directly out of the gigatoken flat buffer!
        start0 = int(keep_starts[0])
        end0 = start0 + total_tokens
        out_ids = flat_raw_ids[start0:end0]
    else:
        out_ids = np.empty(total_tokens, dtype=flat_raw_ids.dtype)
        starts_list = keep_starts.tolist()
        raw_list = keep_raw.tolist()
        pos = 0
        if add_eos:
            for s, rn in zip(starts_list, raw_list, strict=True):
                if rn > 0:
                    out_ids[pos : pos + rn] = flat_raw_ids[s : s + rn]
                out_ids[pos + rn] = eos_id
                pos += rn + 1
        else:
            for s, rn in zip(starts_list, raw_list, strict=True):
                out_ids[pos : pos + rn] = flat_raw_ids[s : s + rn]
                pos += rn

    list_cls = pa.ListArray if total_tokens <= _INT32_MAX else pa.LargeListArray
    offsets_arr = pa.array(offsets)
    ids_col = list_cls.from_arrays(offsets_arr, pa.array(out_ids))
    if include_mask:
        mask_col = list_cls.from_arrays(offsets_arr, pa.array(np.ones(total_tokens, dtype=np.int8)))
        return pa.RecordBatch.from_arrays([ids_col, mask_col], names=["input_ids", "attention_mask"]), post_empty
    return pa.RecordBatch.from_arrays([ids_col], names=["input_ids"]), post_empty


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset:
    """Fast bulk Rust tokenization for ``mode='text'``, returning ``input_ids`` (and ``attention_mask`` if unpacked)."""
    col_f, original_len = _extract_non_empty_arrow_col(dataset, config.text_field)
    include_mask = not config.pack_sequences
    if original_len == 0:
        empty_cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_mask:
            empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        fp = _fast_output_fingerprint(dataset, tokenizer, config, split_name, "tok", 0)
        return _wrap_table_fast(pa.Table.from_pydict(empty_cols), fp)

    n_valid = len(col_f)
    if n_valid == 0:
        _check_and_report_rejections(original_len, 0, config, split_name)

    base_tok = _unwrap_tokenizer(tokenizer)
    eos_id = base_tok.eos_token_id
    truncate = not config.pack_sequences
    workers = max(1, min(num_proc, (n_valid + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS))

    gt = _try_build_verified_gigatoken(tokenizer)
    if gt is not None:
        raw_offsets, flat_raw_ids = _encode_arrow_col_gigatoken(
            gt, col_f, num_proc=num_proc, vocab_size=len(base_tok)
        )
        raw_starts = raw_offsets[:-1]
        raw_lengths = np.diff(raw_offsets)
        slices = [
            (s, min(s + PACK_BATCH_ROWS, n_valid))
            for s in range(0, n_valid, PACK_BATCH_ROWS)
        ]

        def _run_gt_slice(bounds: tuple[int, int]) -> tuple[pa.RecordBatch, int]:
            lo, hi = bounds
            return _build_tokenized_batch_from_raw(
                flat_raw_ids,
                raw_starts[lo:hi],
                raw_lengths[lo:hi],
                eos_id=eos_id,
                append_eos=config.append_eos,
                truncate=truncate,
                max_length=config.max_length,
                include_mask=include_mask,
            )

        if workers == 1:
            results = [_run_gt_slice(b) for b in slices]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_gt_slice, slices))
    else:
        texts = col_f.to_pylist()
        chunks = [texts[i : i + PACK_BATCH_ROWS] for i in range(0, len(texts), PACK_BATCH_ROWS)]
        with _disable_rust_rayon_parallelism():
            backend = _get_clean_backend(tokenizer)

            def _run_hf_chunk(chunk_texts: list[str]) -> tuple[pa.RecordBatch, int]:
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
                results = [_run_hf_chunk(c) for c in chunks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_run_hf_chunk, chunks))

    batches = [b for b, _ in results if b.num_rows > 0]
    post_empty_total = sum(e for _, e in results)
    filtered_len = n_valid - post_empty_total
    _check_and_report_rejections(original_len, filtered_len, config, split_name)

    if not batches:
        empty_cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_mask:
            empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        fp = _fast_output_fingerprint(dataset, tokenizer, config, split_name, "tok", 0)
        return _wrap_table_fast(pa.Table.from_pydict(empty_cols), fp)

    table = pa.Table.from_batches(batches)
    fp = _fast_output_fingerprint(dataset, tokenizer, config, split_name, "tok", table.num_rows)
    return _wrap_table_fast(table, fp)


def fast_tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset:
    """Fused bulk Rust tokenization + exact 1,000-row BFD packing for ``mode='text'``.

    Preserves exact 1,000-row ``coordinated_pack`` batch boundaries, token IDs, and ``seq_lengths``
    while avoiding intermediate Arrow files, Python string copies, and redundant table hashing.
    """
    logger.info(f"[tokenizing and packing {split_name}] Main (rank 0)...")
    col_f, original_len = _extract_non_empty_arrow_col(dataset, config.text_field)
    if original_len == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    n_valid = len(col_f)
    if n_valid == 0:
        _check_and_report_rejections(original_len, 0, config, split_name)

    base_tok = _unwrap_tokenizer(tokenizer)
    eos_id = base_tok.eos_token_id
    overflow: Literal["truncate", "split"] = "split" if config.packing_strategy == "bfd_split" else "truncate"
    guaranteed_non_empty = config.append_eos and eos_id is not None

    gt = _try_build_verified_gigatoken(tokenizer)
    if gt is not None:
        raw_offsets, flat_raw_ids = _encode_arrow_col_gigatoken(
            gt, col_f, num_proc=num_proc, vocab_size=len(base_tok)
        )
        raw_starts = raw_offsets[:-1]
        raw_lengths = np.diff(raw_offsets)

        if guaranteed_non_empty:
            _check_and_report_rejections(original_len, n_valid, config, split_name)
        else:
            non_empty = raw_lengths > 0
            filtered_len = int(non_empty.sum())
            _check_and_report_rejections(original_len, filtered_len, config, split_name)
            if filtered_len < n_valid:
                raw_starts = raw_starts[non_empty]
                raw_lengths = raw_lengths[non_empty]

        n_docs = len(raw_lengths)
        slices = [(s, min(s + PACK_BATCH_ROWS, n_docs)) for s in range(0, n_docs, PACK_BATCH_ROWS)]
        workers = max(1, min(num_proc, len(slices)))

        def _run_gt_pack(bounds: tuple[int, int]) -> pa.RecordBatch:
            lo, hi = bounds
            return _pack_raw_span_batch_with_eos(
                flat_raw_ids,
                raw_starts[lo:hi],
                raw_lengths[lo:hi],
                config.max_length,
                overflow,
                eos_id,
                config.append_eos,
            )

        if workers == 1:
            packed_batches = [_run_gt_pack(b) for b in slices]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                packed_batches = list(pool.map(_run_gt_pack, slices))
    else:
        texts = col_f.to_pylist()
        chunks = [texts[i : i + PACK_BATCH_ROWS] for i in range(0, len(texts), PACK_BATCH_ROWS)]
        workers = max(1, min(num_proc, len(chunks)))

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
        fp = _fast_output_fingerprint(dataset, tokenizer, config, split_name, "pack", 0)
        return _wrap_table_fast(pa.Table.from_pydict({"input_ids": empty_list, "seq_lengths": empty_list}), fp)
    table = pa.Table.from_batches(packed_batches)
    fp = _fast_output_fingerprint(dataset, tokenizer, config, split_name, "pack", table.num_rows)
    return _wrap_table_fast(table, fp)
