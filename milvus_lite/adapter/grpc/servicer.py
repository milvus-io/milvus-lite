"""MilvusServicer — gRPC RPC dispatcher for the MilvusLite engine.

Inherits from ``pymilvus.grpc_gen.milvus_pb2_grpc.MilvusServiceServicer``.
The base class auto-generates UNIMPLEMENTED responses for every method
we don't override, so an empty subclass already returns the right
"not supported" status for the 100+ RPCs we don't plan to implement.

Phase 10.1 ships only the bare minimum needed for pymilvus.connect()
to succeed (Connect + GetVersion). Phase 10.2-10.6 fills in:
    10.2 — Collection lifecycle (Create/Drop/Has/Describe/Show)
    10.3 — Insert/Upsert/Delete/Query/Get  (FieldData ↔ records)
    10.4 — Search/CreateIndex/Load/Release  (the search path)
    10.5 — Partition + Flush + Stats  (rounding out the quickstart)
    10.6 — Error code mapping  (MilvusLiteError → grpc Status)

Implementation discipline (from grpc-adapter-design.md §15):
    The servicer ONLY translates protocol; it never adds engine
    capability. Anything we don't have an engine API for must
    return UNIMPLEMENTED with a friendly message — never silent fail.
"""

from __future__ import annotations

import logging
import json
from typing import TYPE_CHECKING

import grpc
try:
    from pymilvus.grpc_gen import common_pb2, milvus_pb2, milvus_pb2_grpc, schema_pb2
except ImportError as e:
    raise ImportError(
        "Milvus Lite's gRPC adapter requires 'pymilvus' for Milvus protobuf definitions. "
        "Install it with: pip install \"milvus-lite[server]\" "
        "(or pip install \"pymilvus[milvus-lite]\")."
    ) from e

from milvus_lite.adapter.grpc.errors import (
    SUCCESS as _SUCCESS,
    UNEXPECTED_ERROR as _UNEXPECTED_ERROR,
    success_status_kwargs,
    to_status_kwargs,
)
from milvus_lite.adapter.grpc.translators.expr_template import render_expr_template
from milvus_lite.adapter.grpc.translators.index import (
    index_spec_to_kv_pairs,
    kv_pairs_to_index_params_dict,
)
from milvus_lite.adapter.grpc.translators.records import (
    fields_data_to_records,
    records_to_fields_data,
)
from milvus_lite.adapter.grpc.translators.result import build_search_result_data
from milvus_lite.adapter.grpc.translators.schema import (
    milvus_lite_to_milvus_schema,
    milvus_to_milvus_lite_schema,
)
from milvus_lite.adapter.grpc.translators.search import parse_search_request
from milvus_lite.adapter.grpc.function_chain import hit_score_for_chain
from milvus_lite._version import get_version
from milvus_lite.db import DEFAULT_DATABASE_NAME
from milvus_lite.engine.projection import (
    build_projection_plan,
    projection_output_fields,
)
from milvus_lite.exceptions import (
    CollectionNotFoundError,
    MilvusLiteError,
    PartitionNotFoundError,
    SchemaValidationError,
)
from milvus_lite.schema.types import DataType

if TYPE_CHECKING:
    from milvus_lite.db import MilvusLite

logger = logging.getLogger(__name__)


def _kv_pairs_to_dict(pairs) -> dict[str, str]:
    return {
        str(p.key): str(p.value)
        for p in pairs
        if getattr(p, "key", None)
    }


def _dict_to_kv_pairs(values: dict) -> list[common_pb2.KeyValuePair]:
    return [
        common_pb2.KeyValuePair(key=str(key), value=str(value))
        for key, value in values.items()
    ]


def _decode_kv_value(value: str):
    try:
        return json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return value


def _extract_timezone(pairs) -> str | None:
    for kv in pairs:
        if kv.key == "timezone":
            value = _decode_kv_value(kv.value)
            return value if isinstance(value, str) and value else None
    return None


def _extract_time_fields(pairs) -> str | None:
    for kv in pairs:
        if kv.key == "time_fields":
            value = _decode_kv_value(kv.value)
            return value if isinstance(value, str) and value else None
    return None


_hit_score_for_chain = hit_score_for_chain


class MilvusServicer(milvus_pb2_grpc.MilvusServiceServicer):
    """Maps Milvus RPCs onto MilvusLite engine calls.

    Phase 10.1 handles connection-level RPCs only. All data-plane
    methods inherited from MilvusServiceServicer return UNIMPLEMENTED
    via the gRPC default implementation.
    """

    def __init__(self, db: "MilvusLite") -> None:
        self._db = db

    def _database_name(self, request, context=None) -> str:
        db_name = getattr(request, "db_name", "")
        if db_name:
            return db_name
        if context is not None:
            for key, value in context.invocation_metadata():
                if key.lower() == "dbname" and value:
                    return value
        return DEFAULT_DATABASE_NAME

    def _get_collection(self, request, context):
        return self._db.get_collection(
            request.collection_name,
            database_name=self._database_name(request, context),
        )

    # ── Connection-level RPCs ───────────────────────────────────
    #
    # pymilvus.MilvusClient(uri=...) does a Connect call as part of
    # client construction. Without this override the client init
    # would itself raise UNIMPLEMENTED, and users couldn't even open
    # a connection to the server. So this is the absolute minimum
    # surface to ship in Phase 10.1.

    def Connect(self, request, context):
        """Acknowledge the client identity. We don't track sessions
        — every request is processed independently — so this just
        returns a success status with our server identity."""
        return milvus_pb2.ConnectResponse(
            status=common_pb2.Status(code=_SUCCESS, reason=""),
            server_info=common_pb2.ServerInfo(
                build_tags="milvus_lite",
                build_time="",
                git_commit="",
                go_version="",
                deploy_mode="embedded",
            ),
            identifier=0,
        )

    def GetVersion(self, request, context):
        """Return the MilvusLite version string. pymilvus uses this
        as a smoke test for "the server is alive and speaks the
        Milvus protocol"."""
        return milvus_pb2.GetVersionResponse(
            status=common_pb2.Status(code=_SUCCESS, reason=""),
            version=f"milvus_lite-{get_version()}",
        )

    def CheckHealth(self, request, context):
        """Health probe. Always reports healthy — single-process
        embedded servers don't have a partial-failure mode."""
        return milvus_pb2.CheckHealthResponse(
            status=common_pb2.Status(code=_SUCCESS, reason=""),
            isHealthy=True,
            reasons=[],
        )

    # ── Collection lifecycle (Phase 10.2) ───────────────────────

    def CreateCollection(self, request, context):
        """Decode the schema bytes blob, validate, then call
        ``MilvusLite.create_collection``."""
        try:
            proto_schema = schema_pb2.CollectionSchema()
            proto_schema.ParseFromString(request.schema)
            milvus_lite_schema = milvus_to_milvus_lite_schema(proto_schema)
            properties = _kv_pairs_to_dict(getattr(request, "properties", []))
            self._db.create_collection(
                request.collection_name,
                milvus_lite_schema,
                properties=properties,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("CreateCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DropCollection(self, request, context):
        try:
            self._db.drop_collection(
                request.collection_name,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("DropCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def HasCollection(self, request, context):
        try:
            exists = self._db.has_collection(
                request.collection_name,
                database_name=self._database_name(request, context),
            )
            return milvus_pb2.BoolResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                value=exists,
            )
        except Exception as e:
            logger.exception("HasCollection failed: %s", e)
            return milvus_pb2.BoolResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
                value=False,
            )

    def DescribeCollection(self, request, context):
        """Return the collection's schema + basic stats. The Phase 9
        Collection.describe() output is rebuilt into Milvus's
        DescribeCollectionResponse shape."""
        try:
            col = self._get_collection(request, context)
            proto_schema = milvus_lite_to_milvus_schema(col.name, col.schema)
            return milvus_pb2.DescribeCollectionResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                schema=proto_schema,
                collection_name=col.name,
                shards_num=1,
                num_partitions=len(col.list_partitions()),
                properties=_dict_to_kv_pairs(col.schema.properties),
            )
        except MilvusLiteError as e:
            return milvus_pb2.DescribeCollectionResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("DescribeCollection failed: %s", e)
            return milvus_pb2.DescribeCollectionResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def ShowCollections(self, request, context):
        """Return collection names and their in-memory load status."""
        try:
            database_name = self._database_name(request, context)
            names = self._db.list_collections(
                database_name=database_name,
            )
            if request.collection_names:
                requested = set(request.collection_names)
                names = [name for name in names if name in requested]
            percentages = [
                100
                if self._db.get_collection(
                    name, database_name=database_name
                ).load_state == "loaded"
                else 0
                for name in names
            ]
            return milvus_pb2.ShowCollectionsResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                collection_names=names,
                inMemory_percentages=percentages,
                query_service_available=[value == 100 for value in percentages],
                shards_num=[1] * len(names),
            )
        except Exception as e:
            logger.exception("ShowCollections failed: %s", e)
            return milvus_pb2.ShowCollectionsResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    # ── Data CRUD (Phase 10.3) ──────────────────────────────────

    def Insert(self, request, context):
        """Decode columnar fields_data into records, dispatch to
        ``Collection.insert``. Returns a MutationResult with the
        inserted IDs (which double as the success indicator for
        pymilvus's MilvusClient.insert)."""
        try:
            col = self._get_collection(request, context)
            records = fields_data_to_records(
                request.fields_data,
                request.num_rows,
                default_timezone=col._effective_timezone(),  # noqa: SLF001
            )
            partition_name = request.partition_name or "_default"
            inserted_pks = col.insert(records, partition_name=partition_name)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**success_status_kwargs()),
                IDs=self._build_ids_proto(inserted_pks, col),
                insert_cnt=len(inserted_pks),
                succ_index=list(range(len(inserted_pks))),
            )
        except MilvusLiteError as e:
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Insert failed: %s", e)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def Upsert(self, request, context):
        """Upsert with partial update — merges new fields onto existing
        records so callers don't need to provide every field."""
        try:
            col = self._get_collection(request, context)
            records = fields_data_to_records(
                request.fields_data,
                request.num_rows,
                default_timezone=col._effective_timezone(),  # noqa: SLF001
            )
            partition_name = request.partition_name or "_default"
            upserted_pks = col.upsert(records, partition_name=partition_name)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**success_status_kwargs()),
                IDs=self._build_ids_proto(upserted_pks, col),
                upsert_cnt=len(upserted_pks),
                succ_index=list(range(len(upserted_pks))),
            )
        except MilvusLiteError as e:
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Upsert failed: %s", e)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def Delete(self, request, context):
        """Two paths:

        1. Filter expression looks like ``id in [1,2,3]`` → extract pks
           and call ``col.delete(pks=[...])`` directly when no partition
           is specified; when ``partition_name`` is set, narrow ``pks``
           via ``col.get(..., partition_names=[partition_name])`` so
           collection-wide PK tombstones do not affect other partitions.

        2. Any other expression → fall back to "query → extract pks →
           delete", forwarding ``partition_names`` when ``partition_name``
           is set.
        """
        try:
            col = self._get_collection(request, context)
            partition_name = request.partition_name or None
            if partition_name is not None and not col.has_partition(partition_name):
                raise PartitionNotFoundError(partition_name)

            expr = render_expr_template(
                request.expr,
                getattr(request, "expr_template_values", None),
            ) or None

            pks = self._extract_pks_from_expr(expr, col)
            if pks is None or partition_name is not None:
                # Temporarily ensure loaded state for the read pass, then
                # restore — delete should not require explicit load().
                original_state = col._load_state
                if original_state != "loaded":
                    col._load_state = "loaded"
                try:
                    if pks is None:
                        hits = col.query(
                            expr,
                            output_fields=[col._pk_name],
                            partition_names=(
                                [partition_name]
                                if partition_name is not None
                                else None
                            ),
                        )
                    else:
                        hits = col.get(
                            pks,
                            partition_names=[partition_name],
                            output_fields=[col._pk_name],
                        )
                finally:
                    if original_state != "loaded":
                        col._load_state = original_state
                pks = list(dict.fromkeys(r[col._pk_name] for r in hits))

            count = col.delete(pks, partition_name=partition_name)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**success_status_kwargs()),
                IDs=self._build_ids_proto(pks, col),
                delete_cnt=count,
            )
        except MilvusLiteError as e:
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Delete failed: %s", e)
            return milvus_pb2.MutationResult(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def Query(self, request, context):
        """Two paths, same dispatch as Delete:

        1. Expression looks like ``id in [...]`` → call ``col.get(pks)``.
           This is what pymilvus emits for ``client.get(ids=[...])``.

        2. Any other expression → call ``col.query(expr, ...)``.

        Both paths return their results encoded as columnar
        fields_data via the records translator.
        """
        try:
            col = self._get_collection(request, context)
            partition_names = list(request.partition_names) or None
            output_fields = list(request.output_fields) or None
            expr = render_expr_template(
                request.expr,
                getattr(request, "expr_template_values", None),
            ) or None

            # Extract limit and offset from query_params KV list.
            limit = None
            offset = 0
            iterator_request = False
            timezone = _extract_timezone(request.query_params)
            time_fields = _extract_time_fields(request.query_params)
            for kv in request.query_params:
                if kv.key == "limit":
                    try:
                        limit = int(kv.value)
                    except (ValueError, TypeError):
                        pass
                elif kv.key == "offset":
                    try:
                        offset = int(kv.value)
                    except (ValueError, TypeError):
                        pass
                elif kv.key == "iterator":
                    # QueryIterator uses iterator=False while seeking to an
                    # initial offset, but that request still advances a PK
                    # cursor and therefore needs the same stable ordering.
                    iterator_request = True

            # Handle count(*) aggregation
            if output_fields and "count(*)" in output_fields:
                if expr:
                    rows = col.query(
                        expr,
                        partition_names=partition_names,
                        timezone=timezone,
                    )
                    count = len(rows)
                elif partition_names:
                    count = sum(
                        col.partition_num_entities(name)
                        for name in dict.fromkeys(partition_names)
                    )
                else:
                    count = col.num_entities
                # Return count as a single-row result with count field
                count_fd = schema_pb2.FieldData()
                count_fd.field_name = "count(*)"
                count_fd.type = 5  # INT64
                count_fd.scalars.long_data.data.append(count)
                return milvus_pb2.QueryResults(
                    status=common_pb2.Status(**success_status_kwargs()),
                    fields_data=[count_fd],
                    collection_name=col.name,
                    output_fields=["count(*)"],
                )

            projection_plan = build_projection_plan(
                output_fields, col.schema, api_kind="query"
            )

            # Cursor pagination adds ``pk > last_pk`` between requests and
            # therefore requires every page to be in primary-key order.  It
            # must also avoid the get-by-PK fast path, which preserves input
            # order rather than sorting by primary key.
            pks = (
                self._extract_pks_from_expr(expr, col)
                if expr and not iterator_request else None
            )
            if pks is not None:
                rows = col.get(pks, partition_names=partition_names,
                               output_fields=output_fields)
            else:
                rows = col.query(
                    expr,
                    output_fields=output_fields,
                    partition_names=partition_names,
                    limit=limit,
                    offset=offset,
                    timezone=timezone,
                    order_by_pk=iterator_request,
                )

            return milvus_pb2.QueryResults(
                status=common_pb2.Status(**success_status_kwargs()),
                fields_data=records_to_fields_data(
                    rows,
                    col.schema,
                    output_fields=output_fields,
                    projection_plan=projection_plan,
                    time_fields=time_fields,
                    timezone=col._effective_timezone(timezone),  # noqa: SLF001
                ),
                collection_name=col.name,
                output_fields=list(projection_output_fields(
                    projection_plan, col.schema, include_primary=True
                )) if output_fields is not None else [],
                primary_field_name=col._pk_name,
            )
        except MilvusLiteError as e:
            return milvus_pb2.QueryResults(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Query failed: %s", e)
            return milvus_pb2.QueryResults(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    # ── Vector search (Phase 10.4) ──────────────────────────────

    def Search(self, request, context):
        """Decode the search request, dispatch to ``Collection.search``,
        flatten the result back into a SearchResultData proto.

        The hard part is the request decoding (placeholder_group bytes
        → list of query vectors via PlaceholderGroup proto + struct
        unpack), centralized in translators/search.py.

        Metric resolution: pymilvus's MilvusClient.search doesn't
        include metric_type in search_params by default. The Engine resolves
        it using the requested field's index and Function binding.
        """
        try:
            from milvus_lite.adapter.grpc.function_chain import (
                execute_search_function_chain,
                merge_internal_output_fields,
                prepare_search_function_chain,
            )
            from milvus_lite.function.builder import build_hybrid_function_score_chain
            from milvus_lite.function.dataframe import DataFrame
            from milvus_lite.function.types import ID_FIELD, SCORE_FIELD

            col = self._get_collection(request, context)
            parsed = parse_search_request(request)
            parsed["metric_type"] = col.resolve_search_metric(
                parsed.get("anns_field"), parsed["metric_type"],
            )

            group_by_field = parsed.get("group_by_field")
            group_size = parsed.get("group_size") or 1
            strict = parsed.get("group_size_strict") or False
            requested_output_fields = parsed["output_fields"]
            response_projection_plan = build_projection_plan(
                requested_output_fields, col.schema, api_kind="search"
            )
            l2_func = parsed.get("rerank")
            public_chain_plan = prepare_search_function_chain(
                function_chains=parsed["function_chains"],
                has_function_score=parsed["has_function_score"],
                schema=col.schema,
                num_queries=len(parsed["query_vectors"]),
                requested_output_fields=requested_output_fields,
                order_by_fields=parsed.get("order_by_fields"),
            )

            if public_chain_plan is not None:
                search_output_fields = merge_internal_output_fields(
                    requested_output_fields,
                    public_chain_plan.required_fields,
                )
            else:
                internal_output_fields = []
                if l2_func is not None:
                    if group_by_field is not None:
                        internal_output_fields.append(group_by_field)
                    internal_output_fields.extend(
                        list(getattr(l2_func, "input_field_names", []))
                    )
                if requested_output_fields is None:
                    search_output_fields = None
                else:
                    search_output_fields = list(dict.fromkeys(
                        requested_output_fields + internal_output_fields
                    ))

            search_top_k = parsed["top_k"]
            search_offset = parsed.get("offset", 0)
            search_group_by_field = group_by_field
            if public_chain_plan is None and l2_func is not None:
                search_top_k = parsed["top_k"] + search_offset
                if group_by_field is not None:
                    search_top_k = max(search_top_k, parsed["top_k"] * group_size * 3)
                search_top_k = max(search_top_k, parsed["top_k"] * 10)
                search_offset = 0
                search_group_by_field = None

            results = col.search(
                query_vectors=parsed["query_vectors"],
                top_k=search_top_k,
                metric_type=parsed["metric_type"],
                partition_names=parsed["partition_names"],
                expr=parsed["expr"],
                output_fields=search_output_fields,
                anns_field=parsed.get("anns_field"),
                group_by_field=search_group_by_field,
                group_size=group_size,
                strict_group_size=strict,
                radius=parsed.get("radius"),
                range_filter=parsed.get("range_filter"),
                offset=search_offset,
                ranker=parsed.get("ranker"),
                timezone=parsed.get("timezone"),
                search_params=parsed.get("search_params"),
            )

            if public_chain_plan is not None:
                results = execute_search_function_chain(
                    public_chain_plan,
                    results,
                    metric_type=parsed["metric_type"],
                    schema=col.schema,
                    primary_field_name=col._pk_name,  # noqa: SLF001
                    group_by_field=group_by_field,
                )
            elif l2_func is not None:
                chunks = []
                for query_hits in results:
                    chunk = []
                    for hit in query_hits:
                        flat = {
                            ID_FIELD: hit["id"],
                            SCORE_FIELD: hit_score_for_chain(
                                hit, parsed["metric_type"]
                            ),
                        }
                        flat.update(hit.get("entity", {}))
                        chunk.append(flat)
                    chunks.append(chunk)

                search_params = {
                    "limit": parsed["top_k"],
                    "offset": parsed.get("offset", 0),
                    "group_by_field": group_by_field,
                    "group_size": group_size,
                    "metric_types": [parsed["metric_type"]],
                }
                chain = build_hybrid_function_score_chain(
                    l2_func,
                    search_params=search_params,
                    search_metrics=[parsed["metric_type"]],
                    collection_schema=col.schema,
                )
                result_df = chain.execute(DataFrame(chunks))

                from milvus_lite.function.types import GROUP_SCORE_FIELD
                virtual = {ID_FIELD, SCORE_FIELD, GROUP_SCORE_FIELD}
                reranked = []
                for ci in range(result_df.num_chunks):
                    hits = []
                    for row in result_df.chunk(ci):
                        entity = {
                            k: v for k, v in row.items() if k not in virtual
                        }
                        hit = {
                            "id": row[ID_FIELD],
                            "distance": row[SCORE_FIELD],
                            "entity": entity,
                        }
                        if group_by_field is not None and group_by_field in row:
                            hit["_group_by_value"] = row[group_by_field]
                        hits.append(hit)
                    reranked.append(hits)
                results = reranked

            # Apply round_decimal to distance values
            rd = parsed.get("round_decimal", -1)
            if rd >= 0:
                for query_hits in results:
                    for hit in query_hits:
                        hit["distance"] = round(hit["distance"], rd)

            result_data = build_search_result_data(
                results=results,
                schema=col.schema,
                top_k=parsed["top_k"],
                pk_name=col._pk_name,  # noqa: SLF001
                output_fields=requested_output_fields,
                projection_plan=response_projection_plan,
                group_by_field=group_by_field,
                time_fields=parsed.get("time_fields"),
                timezone=col._effective_timezone(parsed.get("timezone")),  # noqa: SLF001
            )

            return milvus_pb2.SearchResults(
                status=common_pb2.Status(**success_status_kwargs()),
                results=result_data,
                collection_name=col.name,
            )
        except MilvusLiteError as e:
            return milvus_pb2.SearchResults(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Search failed: %s", e)
            return milvus_pb2.SearchResults(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    # ── Index lifecycle (Phase 10.4) ────────────────────────────

    def CreateIndex(self, request, context):
        """Decode IndexParams and call ``Collection.create_index``.

        pymilvus's MilvusClient.create_index packs ``index_type``,
        ``metric_type``, ``params``, and (optionally) ``search_params``
        into the ``extra_params`` KeyValuePair list. The translator
        unpacks these into the dict shape Collection.create_index
        consumes.
        """
        try:
            col = self._get_collection(request, context)
            params = kv_pairs_to_index_params_dict(request.extra_params)
            col.create_index(request.field_name, params)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("CreateIndex failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DropIndex(self, request, context):
        try:
            col = self._get_collection(request, context)
            field_name = request.field_name or None
            # Resolve index_name → field_name if field_name not provided
            if field_name is None and request.index_name:
                # Our naming convention: "{field_name}_idx"
                idx_name = request.index_name
                for fn in col._index_specs:  # noqa: SLF001
                    if f"{fn}_idx" == idx_name:
                        field_name = fn
                        break
            col.drop_index(field_name)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("DropIndex failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DescribeIndex(self, request, context):
        """Return the IndexSpec wrapped in a DescribeIndexResponse.

        Returns an INDEX_NOT_FOUND status when there's no matching
        index (pymilvus's describe_index parses this as None rather
        than raising AmbiguousIndexName, which is what would happen
        if we returned SUCCESS + empty list).

        IndexState is always ``Finished`` because Phase 9 builds
        indexes synchronously inside ``load()``.
        """
        try:
            from milvus_lite.exceptions import IndexNotFoundError as _INFE

            col = self._get_collection(request, context)
            all_specs = col._index_specs  # noqa: SLF001

            if not all_specs:
                raise _INFE(
                    f"no index on collection {request.collection_name!r}"
                )

            # Resolve field_name: try request.field_name first, then
            # index_name (pymilvus sends field_name as index_name).
            field_name = request.field_name
            if not field_name and request.index_name:
                # index_name might be the field_name directly, or
                # "{field_name}_idx" convention
                idx_name = request.index_name
                if idx_name in all_specs:
                    field_name = idx_name
                elif idx_name.endswith("_idx"):
                    candidate = idx_name[:-4]
                    if candidate in all_specs:
                        field_name = candidate

            if field_name:
                spec = all_specs.get(field_name)
                if spec is None:
                    raise _INFE(
                        f"no index on field {field_name!r} of "
                        f"collection {request.collection_name!r}"
                    )
                specs_to_report = [spec]
            else:
                specs_to_report = list(all_specs.values())

            num_ent = col.num_entities
            descriptions = [
                milvus_pb2.IndexDescription(
                    index_name=s.field_name,
                    field_name=s.field_name,
                    params=index_spec_to_kv_pairs(s),
                    state=common_pb2.IndexState.Finished,
                    indexed_rows=num_ent,
                    total_rows=num_ent,
                )
                for s in specs_to_report
            ]
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                index_descriptions=descriptions,
            )
        except MilvusLiteError as e:
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("DescribeIndex failed: %s", e)
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    # ── Load / release (Phase 10.4) ─────────────────────────────

    def LoadCollection(self, request, context):
        try:
            col = self._get_collection(request, context)
            col.load()
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("LoadCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def ReleaseCollection(self, request, context):
        try:
            col = self._get_collection(request, context)
            col.release()
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("ReleaseCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def GetLoadingProgress(self, request, context):
        """Polled by pymilvus's load_collection wrapper.

        Our load is synchronous (Phase 9), so once it returns the
        collection is fully loaded → progress 100. If the collection
        is in 'loading' state we still report 0; if released, 0.
        """
        try:
            col = self._get_collection(request, context)
            progress = 100 if col.load_state == "loaded" else 0
            return milvus_pb2.GetLoadingProgressResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                progress=progress,
            )
        except MilvusLiteError as e:
            return milvus_pb2.GetLoadingProgressResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("GetLoadingProgress failed: %s", e)
            return milvus_pb2.GetLoadingProgressResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def GetLoadState(self, request, context):
        """Map Collection._load_state to Milvus's LoadState enum.

            released → LoadStateNotLoad   (1)
            loading  → LoadStateLoading   (2)
            loaded   → LoadStateLoaded    (3)
        """
        try:
            col = self._get_collection(request, context)
            mapping = {
                "released": common_pb2.LoadState.LoadStateNotLoad,
                "loading":  common_pb2.LoadState.LoadStateLoading,
                "loaded":   common_pb2.LoadState.LoadStateLoaded,
            }
            return milvus_pb2.GetLoadStateResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                state=mapping.get(col.load_state, common_pb2.LoadState.LoadStateNotLoad),
            )
        except CollectionNotFoundError:
            return milvus_pb2.GetLoadStateResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                state=common_pb2.LoadState.LoadStateNotExist,
            )
        except MilvusLiteError as e:
            return milvus_pb2.GetLoadStateResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("GetLoadState failed: %s", e)
            return milvus_pb2.GetLoadStateResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    # ── Partition + Flush + Stats (Phase 10.5) ─────────────────

    def CreatePartition(self, request, context):
        try:
            col = self._get_collection(request, context)
            col.create_partition(request.partition_name)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("CreatePartition failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DropPartition(self, request, context):
        try:
            col = self._get_collection(request, context)
            col.drop_partition(request.partition_name)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("DropPartition failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def HasPartition(self, request, context):
        try:
            col = self._get_collection(request, context)
            exists = col.has_partition(request.partition_name)
            return milvus_pb2.BoolResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                value=exists,
            )
        except MilvusLiteError as e:
            return milvus_pb2.BoolResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
                value=False,
            )
        except Exception as e:
            logger.exception("HasPartition failed: %s", e)
            return milvus_pb2.BoolResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
                value=False,
            )

    def ShowPartitions(self, request, context):
        try:
            col = self._get_collection(request, context)
            names = col.list_partitions()
            if request.partition_names:
                requested = set(request.partition_names)
                names = [name for name in names if name in requested]
            percentage = 100 if col.load_state == "loaded" else 0
            return milvus_pb2.ShowPartitionsResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                partition_names=names,
                inMemory_percentages=[percentage] * len(names),
            )
        except MilvusLiteError as e:
            return milvus_pb2.ShowPartitionsResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("ShowPartitions failed: %s", e)
            return milvus_pb2.ShowPartitionsResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def Flush(self, request, context):
        """Flush all named collections. pymilvus sends the collection
        name(s) in request.collection_names (plural)."""
        try:
            db_name = self._database_name(request, context)
            for cname in request.collection_names:
                try:
                    col = self._db.get_collection(cname, database_name=db_name)
                except CollectionNotFoundError:
                    continue
                col.flush()
            return milvus_pb2.FlushResponse(
                status=common_pb2.Status(**success_status_kwargs()),
            )
        except MilvusLiteError as e:
            return milvus_pb2.FlushResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("Flush failed: %s", e)
            return milvus_pb2.FlushResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def GetFlushState(self, request, context):
        """pymilvus polls this after Flush. Phase 9 flush is synchronous
        so the answer is always True (flushed)."""
        return milvus_pb2.GetFlushStateResponse(
            status=common_pb2.Status(**success_status_kwargs()),
            flushed=True,
        )

    def GetCollectionStatistics(self, request, context):
        """Return row_count as a KeyValuePair list. pymilvus's
        get_collection_stats parses these pairs into a dict."""
        try:
            stats = self._db.get_collection_stats(
                request.collection_name,
                database_name=self._database_name(request, context),
            )
            kv_pairs = [
                common_pb2.KeyValuePair(key=str(k), value=str(v))
                for k, v in stats.items()
            ]
            return milvus_pb2.GetCollectionStatisticsResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                stats=kv_pairs,
            )
        except MilvusLiteError as e:
            return milvus_pb2.GetCollectionStatisticsResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("GetCollectionStatistics failed: %s", e)
            return milvus_pb2.GetCollectionStatisticsResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def GetPartitionStatistics(self, request, context):
        """Return row_count for one partition."""
        try:
            stats = self._db.get_partition_stats(
                request.collection_name,
                request.partition_name,
                database_name=self._database_name(request, context),
            )
            kv_pairs = [
                common_pb2.KeyValuePair(key=str(k), value=str(v))
                for k, v in stats.items()
            ]
            return milvus_pb2.GetPartitionStatisticsResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                stats=kv_pairs,
            )
        except MilvusLiteError as e:
            return milvus_pb2.GetPartitionStatisticsResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("GetPartitionStatistics failed: %s", e)
            return milvus_pb2.GetPartitionStatisticsResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def TruncateCollection(self, request, context):
        """Clear collection data while preserving schema and aliases."""
        try:
            self._db.truncate_collection(
                request.collection_name,
                database_name=self._database_name(request, context),
            )
            return milvus_pb2.TruncateCollectionResponse(
                status=common_pb2.Status(**success_status_kwargs()),
            )
        except MilvusLiteError as e:
            return milvus_pb2.TruncateCollectionResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("TruncateCollection failed: %s", e)
            return milvus_pb2.TruncateCollectionResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def CreateDatabase(self, request, context):
        try:
            properties = _kv_pairs_to_dict(getattr(request, "properties", []))
            self._db.create_database(request.db_name, properties=properties or None)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("CreateDatabase failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DropDatabase(self, request, context):
        try:
            self._db.drop_database(request.db_name)
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("DropDatabase failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def ListDatabases(self, request, context):
        try:
            return milvus_pb2.ListDatabasesResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                db_names=self._db.list_databases(),
            )
        except MilvusLiteError as e:
            return milvus_pb2.ListDatabasesResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("ListDatabases failed: %s", e)
            return milvus_pb2.ListDatabasesResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def DescribeDatabase(self, request, context):
        try:
            desc = self._db.describe_database(self._database_name(request, context))
            return milvus_pb2.DescribeDatabaseResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                db_name=desc["name"],
                properties=_dict_to_kv_pairs(desc["properties"]),
            )
        except MilvusLiteError as e:
            return milvus_pb2.DescribeDatabaseResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("DescribeDatabase failed: %s", e)
            return milvus_pb2.DescribeDatabaseResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def AlterDatabase(self, request, context):
        try:
            properties = _kv_pairs_to_dict(getattr(request, "properties", []))
            delete_keys = list(getattr(request, "delete_keys", [])) or None
            self._db.alter_database_properties(
                self._database_name(request, context),
                properties=properties or None,
                delete_keys=delete_keys,
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("AlterDatabase failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    # ── Explicitly UNIMPLEMENTED stubs ─────────────────────────
    #
    # The base class returns UNIMPLEMENTED for every method we don't
    # override, but those responses carry a generic "Method not
    # implemented!" message. For high-frequency RPCs that pymilvus
    # users might hit, we override with a friendlier explanation so
    # error messages point the user in the right direction instead of
    # being cryptic.

    def HybridSearch(self, request, context):
        """Multi-route ANN search with reranking fusion.

        Parses each sub-SearchRequest independently, dispatches to
        Collection.search(), then merges results via FuncChain
        (MergeOp + Sort/GroupBy + Limit + Select).
        """
        try:
            if list(getattr(request, "function_chains", ())):
                raise SchemaValidationError(
                    "function_chains is not supported for hybrid search yet"
                )
            from milvus_lite.adapter.grpc.reranker import parse_rank_params
            from milvus_lite.function.builder import (
                build_hybrid_function_score_chain,
                build_hybrid_rerank_chain,
            )
            from milvus_lite.function.dataframe import DataFrame
            from milvus_lite.function.types import ID_FIELD, SCORE_FIELD
            from milvus_lite.rerank.boost import (
                decode_hybrid_function_score,
                merge_boost_rankers,
            )

            col = self._get_collection(request, context)

            # Parse rank_params
            rp = parse_rank_params(request.rank_params)
            function_score = decode_hybrid_function_score(request.function_score)
            top_level_l0_ranker = function_score.get("boost")
            top_level_l2_func = function_score.get("rerank")
            requested_output_fields = list(request.output_fields) or None
            response_projection_plan = build_projection_plan(
                requested_output_fields, col.schema, api_kind="search"
            )
            hybrid_timezone = _extract_timezone(request.rank_params)
            hybrid_time_fields = _extract_time_fields(request.rank_params)
            output_timezone = hybrid_timezone
            output_time_fields = hybrid_time_fields

            gb_field = rp.get("group_by_field")
            internal_output_fields = []
            if gb_field is not None:
                internal_output_fields.append(gb_field)
            if top_level_l2_func is not None:
                internal_output_fields.extend(
                    list(getattr(top_level_l2_func, "input_field_names", []))
                )
            if requested_output_fields is None:
                route_output_fields = None
            else:
                route_output_fields = list(dict.fromkeys(
                    requested_output_fields + internal_output_fields
                ))

            # Execute each sub-request independently
            all_results = []
            route_metrics = []
            for sub_req in request.requests:
                parsed = parse_search_request(sub_req)
                parsed["metric_type"] = col.resolve_search_metric(
                    parsed.get("anns_field"), parsed["metric_type"],
                )
                route_timezone = parsed.get("timezone") or hybrid_timezone
                if output_timezone is None and parsed.get("timezone") is not None:
                    output_timezone = parsed.get("timezone")
                if output_time_fields is None and parsed.get("time_fields") is not None:
                    output_time_fields = parsed.get("time_fields")
                sub_ranker = merge_boost_rankers(
                    parsed.get("ranker"),
                    top_level_l0_ranker,
                )
                sub_top_k = parsed["top_k"]
                if gb_field is not None:
                    gb_size = rp.get("group_size") or 1
                    sub_top_k = max(sub_top_k, rp["limit"] * gb_size * 3)
                if sub_ranker is not None:
                    sub_top_k = max(sub_top_k, rp["limit"] * 10)
                results = col.search(
                    query_vectors=parsed["query_vectors"],
                    top_k=sub_top_k,
                    metric_type=parsed["metric_type"],
                    partition_names=parsed.get("partition_names") or (
                        list(request.partition_names) or None
                    ),
                    expr=parsed["expr"],
                    output_fields=route_output_fields,
                    anns_field=parsed.get("anns_field"),
                    ranker=sub_ranker,
                    timezone=route_timezone,
                    search_params=parsed.get("search_params"),
                )
                all_results.append(results)
                route_metrics.append(parsed["metric_type"])

            # Convert each route to DataFrame with $id/$score virtual columns
            dfs = []
            for route_results, metric_type in zip(all_results, route_metrics):
                chunks = []
                for query_hits in route_results:
                    chunk = []
                    for hit in query_hits:
                        flat = {
                            ID_FIELD: hit["id"],
                            SCORE_FIELD: hit_score_for_chain(hit, metric_type),
                        }
                        flat.update(hit.get("entity", {}))
                        chunk.append(flat)
                    chunks.append(chunk)
                dfs.append(DataFrame(chunks))

            # Build and execute rerank chain
            search_params = {
                "limit": rp["limit"],
                "offset": rp["offset"],
                "group_by_field": gb_field,
                "group_size": rp.get("group_size") or 1,
                "metric_types": route_metrics,
            }
            if top_level_l2_func is not None:
                chain = build_hybrid_function_score_chain(
                    top_level_l2_func,
                    search_params=search_params,
                    search_metrics=route_metrics,
                    collection_schema=col.schema,
                )
            else:
                chain = build_hybrid_rerank_chain(
                    strategy=rp["strategy"],
                    params=rp["params"],
                    search_params=search_params,
                )
            result_df = chain.execute(*dfs)

            # Convert chain rows back to the SearchResultData input shape.
            # For L2 rerank/merge, the value in "distance" is already the
            # final score stored in SearchResultData.scores.
            from milvus_lite.function.types import GROUP_SCORE_FIELD
            _virtual = {ID_FIELD, SCORE_FIELD, GROUP_SCORE_FIELD}
            merged = []
            for ci in range(result_df.num_chunks):
                hits = []
                for row in result_df.chunk(ci):
                    entity = {k: v for k, v in row.items() if k not in _virtual}
                    hit = {
                        "id": row[ID_FIELD],
                        "distance": row[SCORE_FIELD],
                        "entity": entity,
                    }
                    if gb_field is not None and gb_field in row:
                        hit["_group_by_value"] = row[gb_field]
                    hits.append(hit)
                merged.append(hits)

            # Build response
            output_fields = requested_output_fields
            result_data = build_search_result_data(
                results=merged,
                schema=col.schema,
                top_k=rp["limit"],
                pk_name=col._pk_name,  # noqa: SLF001
                output_fields=output_fields,
                projection_plan=response_projection_plan,
                group_by_field=gb_field,
                time_fields=output_time_fields,
                timezone=col._effective_timezone(output_timezone),  # noqa: SLF001
            )

            return milvus_pb2.SearchResults(
                status=common_pb2.Status(**success_status_kwargs()),
                results=result_data,
                collection_name=col.name,
            )
        except MilvusLiteError as e:
            return milvus_pb2.SearchResults(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("HybridSearch failed: %s", e)
            return milvus_pb2.SearchResults(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def RenameCollection(self, request, context):
        try:
            self._db.rename_collection(
                request.oldName,
                request.newName,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("RenameCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def CreateAlias(self, request, context):
        try:
            self._db.create_alias(
                request.collection_name,
                request.alias,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("CreateAlias failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def AlterAlias(self, request, context):
        try:
            self._db.alter_alias(
                request.collection_name,
                request.alias,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("AlterAlias failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DropAlias(self, request, context):
        try:
            self._db.drop_alias(
                request.alias,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("DropAlias failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def DescribeAlias(self, request, context):
        try:
            info = self._db.describe_alias(
                request.alias,
                database_name=self._database_name(request, context),
            )
            return milvus_pb2.DescribeAliasResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                alias=info["alias"],
                collection=info["collection"],
            )
        except MilvusLiteError as e:
            return milvus_pb2.DescribeAliasResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("DescribeAlias failed: %s", e)
            return milvus_pb2.DescribeAliasResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def ListAliases(self, request, context):
        try:
            collection_name = request.collection_name or None
            db_name = self._database_name(request, context)
            aliases = self._db.list_aliases(
                collection_name,
                database_name=db_name,
            )
            resolved = (
                self._db.resolve_collection_name(collection_name, database_name=db_name)
                if collection_name else ""
            )
            return milvus_pb2.ListAliasesResponse(
                status=common_pb2.Status(**success_status_kwargs()),
                collection_name=resolved,
                aliases=aliases,
            )
        except MilvusLiteError as e:
            return milvus_pb2.ListAliasesResponse(
                status=common_pb2.Status(**to_status_kwargs(e)),
            )
        except Exception as e:
            logger.exception("ListAliases failed: %s", e)
            return milvus_pb2.ListAliasesResponse(
                status=common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e)),
            )

    def AlterCollection(self, request, context):
        try:
            properties = _kv_pairs_to_dict(getattr(request, "properties", []))
            delete_keys = list(getattr(request, "delete_keys", [])) or None
            self._db.alter_collection_properties(
                request.collection_name,
                properties=properties or None,
                delete_keys=delete_keys,
                database_name=self._database_name(request, context),
            )
            return common_pb2.Status(**success_status_kwargs())
        except MilvusLiteError as e:
            return common_pb2.Status(**to_status_kwargs(e))
        except Exception as e:
            logger.exception("AlterCollection failed: %s", e)
            return common_pb2.Status(code=_UNEXPECTED_ERROR, reason=str(e))

    def LoadPartitions(self, request, context):
        return self._unimplemented(
            context, "LoadPartitions",
            "partition-level load is not supported; use load_collection instead",
        )

    def ReleasePartitions(self, request, context):
        return self._unimplemented(
            context, "ReleasePartitions",
            "partition-level release is not supported; use release_collection instead",
        )

    def ManualCompaction(self, request, context):
        """Compaction runs automatically after flush. pymilvus
        exposes compact() → ManualCompaction, but the engine doesn't
        have an on-demand trigger via the Collection API yet. Return
        success so pymilvus clients don't crash — the effect is already
        achieved by the automatic post-flush compaction."""
        return milvus_pb2.ManualCompactionResponse(
            status=common_pb2.Status(**success_status_kwargs()),
        )

    def GetCompactionState(self, request, context):
        return milvus_pb2.GetCompactionStateResponse(
            status=common_pb2.Status(**success_status_kwargs()),
            state=common_pb2.CompactionState.Completed,
        )

    # ── Helpers ─────────────────────────────────────────────────

    def _build_ids_proto(self, pks, col):
        """Construct an ``IDs`` proto from a list of pk values.

        Picks the int_id or str_id slot based on the pk field's
        DataType. We don't (yet) handle mixed-type pk lists — Milvus
        doesn't either; pks must all be the same type.
        """
        from pymilvus.grpc_gen import schema_pb2 as _schema_pb2
        ids = _schema_pb2.IDs()
        pk_field = next((f for f in col.schema.fields if f.is_primary), None)
        if pk_field is None or not pks:
            return ids
        if pk_field.dtype == DataType.VARCHAR:
            ids.str_id.data.extend([str(p) for p in pks])
        else:
            ids.int_id.data.extend([int(p) for p in pks])
        return ids

    @staticmethod
    def _extract_pks_from_expr(expr: str, col) -> "list | None":
        """If *expr* is the trivial ``<pk_field> in [v1, v2, ...]`` form,
        return the pk list. Otherwise return None to signal "fall back
        to the general query path".

        This pattern is what pymilvus's ``client.get(ids=[...])`` emits
        — recognizing it lets us route directly to ``col.get`` instead
        of doing a full filter pass.
        """
        if not expr:
            return None
        from milvus_lite.search.filter import parse_expr
        from milvus_lite.search.filter.ast import InOp, FieldRef, IntLit, StringLit
        try:
            ast = parse_expr(expr)
        except Exception:
            return None
        if not isinstance(ast, InOp):
            return None
        if not isinstance(ast.field, FieldRef):
            return None
        if ast.field.name != col._pk_name:
            return None
        if ast.negate:
            return None  # "not in" — too broad, fall through to query
        pks: list = []
        for el in ast.values.elements:
            if isinstance(el, IntLit):
                pks.append(el.value)
            elif isinstance(el, StringLit):
                pks.append(el.value)
            else:
                return None  # mixed/non-literal — fall back
        return pks

    @staticmethod
    def _unimplemented(context, rpc_name: str, reason: str = "") -> common_pb2.Status:
        """Build a friendly UNIMPLEMENTED status. Used by stubs that
        need to return a Status-shaped response (some RPCs return
        Status directly; others wrap it in a richer message). The
        gRPC context is also marked so the client sees the proper
        StatusCode."""
        msg = f"MilvusLite does not support {rpc_name}"
        if reason:
            msg += f": {reason}"
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details(msg)
        return common_pb2.Status(
            code=_UNEXPECTED_ERROR,
            reason=msg,
        )
