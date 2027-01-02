"""Search candidate assembler.

Merges segments (on-disk Parquet caches) and the live MemTable into a
single candidate set ready for the bitmap pipeline + distance computation.

This is the only module in the search/ package that knows about both
storage layer types (Segment, MemTable) AND the filter subsystem —
keeping the rest of the search package storage-agnostic AND filter-
agnostic.
"""

from __future__ import annotations

from heapq import merge
from itertools import chain, groupby
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from milvus_lite.index.scalar import IndexedFilterPlan
    from milvus_lite.search.filter.semantic import CompiledExpr
    from milvus_lite.storage.delta_index import DeltaIndex
    from milvus_lite.storage.memtable import MemTable
    from milvus_lite.storage.segment import Segment


"""Record source for deferred materialization."""
RecordSource = Tuple[Any, int]  # (segment_or_memtable, row_index)


def scoped_segments(
    segments: Iterable["Segment"], partition_names: Optional[List[str]],
) -> Tuple[List["Segment"], Optional[dict[Any, int]]]:
    """Select data sources and check other partitions for newer PKs.

    Track only keys present in the selected segments. No scalar or vector
    buffers are needed from excluded segments.
    """
    if not partition_names:
        return [seg for seg in segments if seg.num_rows], None
    partitions = set(partition_names)
    selected, excluded = [], []
    for seg in segments:
        if seg.num_rows:
            (selected if seg.partition in partitions else excluded).append(seg)

    versions = dict.fromkeys(chain.from_iterable(seg.pks for seg in selected), -1)
    for seg in excluded:
        for pk in versions.keys() & seg.pk_to_row.keys():
            versions[pk] = max(versions[pk], int(seg.seqs[seg.pk_to_row[pk]]))
    return selected, versions


def segment_pk_page(
    segments: Iterable["Segment"],
    delta_index: "DeltaIndex",
    pk_name: str,
    filter_compiled: Optional["CompiledExpr"],
    partition_names: Optional[List[str]],
    offset: int,
    limit: int,
) -> Optional[List[RecordSource]]:
    """Return one ordered page, or None for filters requiring a full scan."""
    from milvus_lite.search.filter.ast import CmpOp, FieldRef, IntLit, StringLit

    # Unfiltered query_iterator sends an empty expression on the first
    # request, then exactly pk > last_pk. Never drop a residual predicate.
    after = None
    if filter_compiled is not None:
        expr = filter_compiled.ast
        if not (
            isinstance(expr, CmpOp) and expr.op == ">"
            and isinstance(expr.left, FieldRef) and expr.left.name == pk_name
            and isinstance(expr.right, (IntLit, StringLit))
        ):
            return None
        after = expr.right.value
        if isinstance(after, int) and not -(1 << 63) <= after < (1 << 63):
            return None  # preserve Arrow's out-of-range error

    def candidates(seg):
        for pk in seg.iter_pks_after(after):
            row = seg.pk_to_row[pk]
            yield pk, int(seg.seqs[row]), seg, row

    partitions = set(partition_names) if partition_names else None
    streams = []
    excluded = []
    for seg in segments:
        if len(seg.pk_to_row) != seg.num_rows:
            return None  # Multiple versions within one segment need the full mask.
        if partitions is not None and seg.partition not in partitions:
            excluded.append(seg)
            continue
        streams.append(candidates(seg))

    page = []
    # Match build_valid_mask: resolve updates before applying tombstones
    # and only count live rows toward the requested offset and limit.
    by_pk, by_seq = itemgetter(0), itemgetter(1)
    for pk, versions in groupby(merge(*streams, key=by_pk), key=by_pk):
        _, seq, seg, row = max(versions, key=by_seq)
        if delta_index.is_deleted(pk, seq):
            continue
        if any(
            int(other.seqs[i]) > seq
            for other in excluded if (i := other.find_row(pk)) is not None
        ):
            continue
        if offset:
            offset -= 1
            continue
        page.append((seg, row))
        if len(page) == limit:
            break
    return page


def assemble_candidates(
    segments: Iterable["Segment"],
    memtable: "MemTable",
    vector_field: Optional[str],
    partition_names: Optional[List[str]] = None,
    filter_compiled: Optional["CompiledExpr"] = None,
    indexed_filter_plan: Optional["IndexedFilterPlan"] = None,
    include_sources: bool = True,
) -> Tuple[List[Any], np.ndarray, np.ndarray, List[RecordSource], Optional[np.ndarray]]:
    """Build the unified candidate arrays.

    Pass vector_field=None to skip dense buffers and include_sources=False
    when only keys, sequences and the predicate mask are needed.

    Returns:
        all_pks:        list of pk values (length N total)
        all_seqs:       np.ndarray[uint64], shape (N,)
        all_vectors:    np.ndarray[float32], shape (N, dim)
        all_rec_sources: list of (source_obj, row_idx) for deferred
                        materialization. source_obj is a Segment or
                        the MemTable. Call source_obj.row_to_dict(row_idx)
                        or memtable.materialize_row(*ref) to get the dict.
        filter_mask:    np.ndarray[bool] (length N) or None
    """
    from milvus_lite.search.filter import evaluate_mask
    from milvus_lite.search.indexed_filter import evaluate_segment_filter

    selected, excluded_versions = scoped_segments(segments, partition_names)

    pk_chunks: List[List[Any]] = []
    seq_chunks: List[np.ndarray] = []
    vec_chunks: List[np.ndarray] = []
    rec_source_chunks: List[List[RecordSource]] = []
    filter_chunks: List[np.ndarray] = []

    # ── segments (deferred materialization) ────────────────────
    for seg in selected:
        pk_chunks.append(list(seg.pks))
        seq_chunks.append(seg.seqs)
        if vector_field is not None:
            vec_chunks.append(seg.vectors)
        # Store (segment, row_idx) refs — NO row_to_dict call here
        if include_sources:
            rec_source_chunks.append([(seg, i) for i in range(seg.num_rows)])
        if filter_compiled is not None:
            filter_chunks.append(
                evaluate_segment_filter(seg, filter_compiled, indexed_filter_plan)
            )

    # ── memtable (deferred materialization) ─────────────────────
    mt_pks, mt_seqs, mt_vecs, mt_row_refs, mt_table = memtable.to_search_snapshot(
        excluded_versions=excluded_versions,
        vector_field=vector_field,
        partition_names=partition_names,
        include_table=filter_compiled is not None,
    )
    if mt_pks:
        pk_chunks.append(mt_pks)
        seq_chunks.append(mt_seqs)
        vec_chunks.append(mt_vecs)
        # Store (memtable, (batch_idx, row_idx)) refs
        if include_sources:
            rec_source_chunks.append([(memtable, ref) for ref in mt_row_refs])
        if filter_compiled is not None and mt_table is not None:
            filter_chunks.append(evaluate_mask(filter_compiled, mt_table))

    # ── concatenate ─────────────────────────────────────────────
    if not pk_chunks:
        empty_filter = np.zeros(0, dtype=bool) if filter_compiled is not None else None
        return ([], np.zeros(0, dtype=np.uint64),
                np.zeros((0, 0), dtype=np.float32), [], empty_filter)

    all_pks: List[Any] = []
    for chunk in pk_chunks:
        all_pks.extend(chunk)

    all_seqs = np.concatenate(seq_chunks)

    dim = next((v.shape[1] for v in vec_chunks if v.shape[1] > 0), 0)
    if dim == 0:
        all_vectors = np.zeros((len(all_pks), 0), dtype=np.float32)
    else:
        normalized_chunks = []
        for v in vec_chunks:
            if v.size == 0:
                continue
            if v.shape[1] != dim:
                raise ValueError(
                    f"vector dim mismatch across candidate sources: {v.shape[1]} vs {dim}"
                )
            normalized_chunks.append(v.astype(np.float32, copy=False))
        all_vectors = (np.concatenate(normalized_chunks, axis=0)
                       if normalized_chunks
                       else np.zeros((0, dim), dtype=np.float32))

    all_rec_sources: List[RecordSource] = []
    for chunk in rec_source_chunks:
        all_rec_sources.extend(chunk)

    if filter_compiled is not None:
        filter_mask = (np.concatenate(filter_chunks)
                       if filter_chunks else np.zeros(0, dtype=bool))
    else:
        filter_mask = None

    if excluded_versions and max(excluded_versions.values()) >= 0:
        if filter_mask is None:
            filter_mask = np.ones(len(all_pks), dtype=bool)
        for i, pk in enumerate(all_pks):
            if excluded_versions.get(pk, -1) > int(all_seqs[i]):
                filter_mask[i] = False

    return all_pks, all_seqs, all_vectors, all_rec_sources, filter_mask


def materialize_record(source: RecordSource) -> dict:
    """Materialize a single record from a RecordSource reference.

    Works for both Segment sources (source_obj.row_to_dict(row_idx))
    and MemTable sources (memtable.materialize_row(batch_idx, row_idx)).
    """
    source_obj, ref = source
    # Segment: ref is an int (row index)
    if isinstance(ref, int):
        return source_obj.row_to_dict(ref)
    # MemTable: ref is (batch_idx, row_idx)
    batch_idx, row_idx = ref
    return source_obj.materialize_row(batch_idx, row_idx)
