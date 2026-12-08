# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@Gogo2015`
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

Base Halo's offline text preparation (`prepare_dataset.py --mode text --pack_sequences`) spent most of its wall clock on 16 CPUs across four avoidable bottlenecks: copying local Parquet into an Arrow cache and MD5-hashing the full table inside `Dataset.__init__`, running `datasets.map` across 16 forked Python workers with per-row HF tokenizer dispatch and dead `attention_mask` allocation, materializing intermediate Arrow temp files between tokenize/filter/pack, and running TRL's Arrow-struct `_pack_bfd`.

Three modular changes fix these directly while keeping output `input_ids` and `seq_lengths` bit-for-bit identical:

1. **Direct PyArrow Parquet read with lightweight fingerprint** (`halo/data/sources/loading.py`): Single local `.parquet` files load via `pyarrow.parquet.read_table` wrapped in `Dataset(InMemoryTable(table), fingerprint=...)` using path/stat/schema + 4 KB header hash, skipping the intermediate disk cache copy and full-table MD5 hash.
2. **Zero-copy Arrow-to-`gigatoken` bulk encoding with automatic HF fallback** (`halo/data/pipeline/fast_text_pack.py`, `halo/data/preprocessed/tokenization.py`): Converts non-empty Arrow string columns directly to a non-nullable Awkward string view (skipping `pc.filter` copies when zero rows are null/empty), verifies bit-for-bit parity on Halo's `_equivalence_probes` against `backend_tokenizer.encode_batch_fast`, and bulk-encodes in-process via Halo's preinstalled `gigatoken` Rust encoder (automatically falling back to threaded HF `encode_batch_fast` whenever `gigatoken` is unavailable or any probe differs).
3. **Single-pass fused EOS + exact-BFD packing** (`halo/data/pipeline/fast_text_pack.py`, `halo/data/preprocessed/preparation.py`, `halo/data/pipeline/coordinated_map.py`): Packs each 1,000-row batch directly from the flat token buffer with a Python bitmask for O(1) best-fit bin selection, writing `eos_id` in the same copy pass (matching TRL's `_pack_bfd` truncation and `bfd_split` boundary semantics exactly) and wrapping output batches with a deterministic lightweight fingerprint.

## Result

- **Headline:** `4,577.1 -> 31,142.9 rows/s` (**`6.8041×`**, `+580.41%`, outside noise).
- **Conditions:** 16 pinned CPUs (CPUs 0–15) on an NVIDIA H200 host (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, reference row `nemotron-3.5-lightning-data-processing-cpu16` (`HuggingFaceFW/fineweb-edu`, `sample/10BT/000_00000.parquet`), 1 discarded warm-up launch + 3 interleaved cold repeats per side vs `base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`.
- **Verification:** All checks passed on every repeat (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`). Median launch-to-exit dropped from `35.2 s` to `16.8 s` (`18.4 s` saved vs `18.6 s` saved in clock); warm-up ratio `1.01`; CPU share dropped from `0.73` to `0.11` CPU-s per pinned CPU-s (process tree and cgroup). All 141 CPU tests in `tests/cpu/data/`, `test_reference_preparation.py`, and `test_gigatoken_backend.py` pass alongside `ruff check`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Runs on 16 pinned CPUs (measured on an H200 host) in under 1 minute, matching `batch_digests_sha256` (`1886f67c7816a4b2c59c0b9a4d8ec9d408d0d742ffee60a6d7a32db85728d055`) between fresh `git archive` exports of `base_commit` and HEAD. Full 3-repeat artifacts are committed under `competition/artifacts/opt-nemotron/`.

## What it builds on

Nothing beyond Halo (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`) and the packages already installed in Halo 1.3.0 (`pyarrow`, `datasets`, `tokenizers`, `gigatoken`, `awkward`, `numpy`).

## Limits

Applies to raw-text offline preparation (`mode=text`) and Arrow BFD packing (`bfd`, `bfd_split`); chat-template and VLM preparation keep Halo's existing `coordinated_map` path. Zero-copy `gigatoken` bulk encoding activates only when `gigatoken` and `awkward` are installed and every equivalence probe matches the HF tokenizer bit for bit; unsupported tokenizers fall back to threaded HF `encode_batch_fast`. Multi-file Parquet globs and remote Hub/S3 inputs keep `datasets.load_dataset` for initial loading.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
