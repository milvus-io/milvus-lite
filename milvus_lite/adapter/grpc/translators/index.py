"""IndexParams ↔ IndexSpec translation.

The Milvus protocol carries index parameters as a list of
``KeyValuePair`` (string key, string value). pymilvus's
``IndexParams.add_index()`` produces this list with the following
well-known keys:

    field_name      → IndexSpec.field_name (also explicit on the request)
    index_type      → IndexSpec.index_type ("HNSW" / "BRUTE_FORCE" / ...)
    metric_type     → IndexSpec.metric_type ("COSINE" / "L2" / "IP")
    params          → JSON-encoded dict, becomes IndexSpec.build_params
    M, efConstruction → HNSW build settings flattened by IndexParams.add_index()

We accept any other keys but ignore them — pymilvus may emit
``index_name`` or ``mmap.enabled`` etc. that have no MilvusLite
counterpart. Forward-compat is more useful here than strict rejection.

The reverse path (IndexSpec → IndexDescription proto for the
DescribeIndex response) flattens build_params back into KeyValuePair
form so pymilvus's describe_index can read it back.
"""

from __future__ import annotations

import json
from typing import Iterable, List

from milvus_lite.exceptions import SchemaValidationError
from milvus_lite.index.spec import IndexSpec


def kv_pairs_to_index_params_dict(extra_params: Iterable) -> dict:
    """Decode the CreateIndexRequest.extra_params KeyValuePair list
    into a dict suitable for ``Collection.create_index(field, params)``.

    Args:
        extra_params: iterable of common_pb2.KeyValuePair messages

    Returns:
        ``{"index_type": ..., "metric_type": ..., "params": {...},
            "search_params": {...}}``  — the index_params shape
        Collection.create_index consumes. Omitted index_type and
        metric_type are resolved against the field schema by the engine.

    Raises:
        SchemaValidationError: an explicit index_type is empty
    """
    kv: dict[str, str] = {p.key: p.value for p in extra_params}

    index_type = kv.get("index_type", "")
    if "index_type" in kv and not index_type:
        raise SchemaValidationError("create_index 'index_type' must not be empty")

    # `params` is a JSON-encoded string in the wire format. pymilvus
    # uses utils.dumps which is plain json.dumps for dicts.
    raw_params = kv.get("params")
    if raw_params:
        try:
            build_params = json.loads(raw_params)
            if not isinstance(build_params, dict):
                build_params = {}
        except (json.JSONDecodeError, ValueError):
            build_params = {}
    else:
        build_params = {}

    # IndexParams.add_index() can flatten build parameters into extra_params.
    # Keep explicit values from the nested JSON when both forms are present.
    if index_type.upper() in ("HNSW", "HNSW_SQ"):
        for key in ("M", "efConstruction"):
            if key in kv and key not in build_params:
                try:
                    build_params[key] = int(kv[key])
                except ValueError as exc:
                    raise SchemaValidationError(
                        f"create_index expects an integer for {key}"
                    ) from exc

    raw_search = kv.get("search_params")
    if raw_search:
        try:
            search_params = json.loads(raw_search)
            if not isinstance(search_params, dict):
                search_params = {}
        except (json.JSONDecodeError, ValueError):
            search_params = {}
    else:
        search_params = {}

    out = {
        "params": build_params,
        "search_params": search_params,
    }
    if index_type:
        out["index_type"] = index_type
    if "metric_type" in kv:
        out["metric_type"] = kv["metric_type"]
    return out


def index_spec_to_kv_pairs(spec: IndexSpec) -> List:
    """Build the IndexDescription.params KeyValuePair list for a
    DescribeIndex response.

    Mirrors how pymilvus's describe_index parses the response: it
    looks at the ``params`` KeyValuePair list and reconstructs the
    index_type / metric_type / params dict.
    """
    from pymilvus.grpc_gen import common_pb2

    pairs: List = []

    def _add(k: str, v: str) -> None:
        pairs.append(common_pb2.KeyValuePair(key=k, value=v))

    _add("index_type", spec.index_type)
    _add("metric_type", spec.metric_type)
    if spec.build_params:
        _add("params", json.dumps(dict(spec.build_params), sort_keys=True))
    if spec.search_params:
        _add("search_params", json.dumps(dict(spec.search_params), sort_keys=True))

    return pairs
