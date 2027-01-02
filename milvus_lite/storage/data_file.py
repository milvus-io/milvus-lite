"""Data Parquet file IO — stateless helpers.

Path layout:
    {data_dir}/partitions/{partition}/data/data_{seq_min:06d}_{seq_max:06d}.parquet

Files are immutable: written once, never modified, eventually deleted by
compaction. The on-disk schema is build_data_schema(schema): _seq +
user fields + [$meta]. No _partition column (partition is encoded in
the path).
"""

from __future__ import annotations

import os
import re
from typing import Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from milvus_lite.constants import DATA_FILE_TEMPLATE, SEQ_FORMAT_WIDTH
from milvus_lite.storage.durability import write_parquet_durable
from milvus_lite.storage.paths import persisted_rel_path


_VECTOR_VALIDITY = b"milvus_lite.vector_validity"
_DATA_NAME_RE = re.compile(r"^data_(\d+)_(\d+)\.parquet$")
_DELTA_NAME_RE = re.compile(r"^delta_(\d+)_(\d+)\.parquet$")


def write_data_file(
    table: pa.Table,
    partition_dir: str,
    seq_min: int,
    seq_max: int,
) -> str:
    """Write *table* to a data Parquet file.

    Args:
        table: Arrow Table matching ``build_data_schema(schema)``.
        partition_dir: absolute path of the partition directory
            (typically ``{data_dir}/partitions/{partition}``).
        seq_min: smallest _seq in the table (used in filename).
        seq_max: largest _seq in the table.

    Returns:
        Relative path of the written file inside ``partition_dir``,
        i.e. ``"data/data_000001_000010.parquet"``. The Manifest stores
        these relative paths so the data_dir is relocatable.
    """
    rel_dir = "data"
    abs_dir = os.path.join(partition_dir, rel_dir)
    os.makedirs(abs_dir, exist_ok=True)

    filename = DATA_FILE_TEMPLATE.format(
        min=seq_min, max=seq_max, w=SEQ_FORMAT_WIDTH
    )
    rel_path = persisted_rel_path(rel_dir, filename)
    abs_path = os.path.join(partition_dir, rel_dir, filename)

    # Older PyArrow versions cannot round-trip null FixedSizeLists in
    # Parquet. Store the Arrow validity bitmap alongside a dense column,
    # keeping genuine zero vectors distinguishable from null placeholders.
    for i, field in enumerate(table.schema):
        if not pa.types.is_fixed_size_list(field.type) or not table.column(i).null_count:
            continue
        column = table.column(i)
        validity = column.is_valid().combine_chunks().buffers()[1].to_pybytes()
        metadata = {**(field.metadata or {}), _VECTOR_VALIDITY: validity}
        zero = pa.scalar([0.0] * field.type.list_size, type=field.type)
        table = table.set_column(i, field.with_metadata(metadata), column.fill_null(zero))

    write_parquet_durable(table, abs_path)
    return rel_path


def read_data_file(path: str) -> pa.Table:
    """Read a data Parquet file and return its Arrow Table."""
    table = pq.read_table(path)
    for i, field in enumerate(table.schema):
        if not field.metadata or _VECTOR_VALIDITY not in field.metadata:
            continue
        metadata = field.metadata
        bitmap = metadata.pop(_VECTOR_VALIDITY)
        values = table.column(i).combine_chunks().values
        column = pa.Array.from_buffers(
            field.type, len(table), [pa.py_buffer(bitmap)], children=[values],
        )
        table = table.set_column(i, field.with_metadata(metadata or None), column)
    return table


def parse_seq_range(filename: str) -> Tuple[int, int]:
    """Extract (seq_min, seq_max) from a data or delta filename.

    Accepts both ``data_NNN_MMM.parquet`` and ``delta_NNN_MMM.parquet``.
    """
    base = os.path.basename(filename)
    m = _DATA_NAME_RE.match(base) or _DELTA_NAME_RE.match(base)
    if m is None:
        raise ValueError(f"not a data/delta filename: {filename!r}")
    return int(m.group(1)), int(m.group(2))


def get_file_size(path: str) -> int:
    """Return file size in bytes — used by compaction bucketing."""
    return os.path.getsize(path)
