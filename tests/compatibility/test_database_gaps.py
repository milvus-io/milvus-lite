"""Executable gaps in database-name compatibility with upstream Milvus.

The naming cases execute only the upstream
``test_milvus_client_create_database_invalid_db_name`` create scenario.
"""

import sys

import pytest
from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from milvus_lite.adapter.grpc.server import start_server_in_thread


@pytest.fixture
def grpc_server(tmp_path):
    # Isolate each case so teardown never has to select an invalid database
    # name. Non-ASCII names in gRPC metadata trigger repeated SDK retries.
    server, db, port = start_server_in_thread(str(tmp_path))
    try:
        yield port
    finally:
        server.stop(grace=2).wait()
        db.close()


@pytest.fixture
def database_client(grpc_server):
    client = MilvusClient(uri=f"http://127.0.0.1:{grpc_server}")
    try:
        yield client
    finally:
        client.close()


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "Upstream Milvus rejects names outside its identifier grammar, while "
        "Milvus Lite currently accepts filesystem-safe names"
    ),
)
@pytest.mark.parametrize(
    "database_name",
    [
        "12-s",
        "12 s",
        "(mn)",
        "中文",
        "%$#",
        pytest.param(
            "  ",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Windows cannot represent a directory name of only spaces",
            ),
        ),
    ],
)
def test_create_database_rejects_upstream_invalid_names(
    database_client,
    database_name,
):
    databases_before = database_client.list_databases()
    try:
        database_client.create_database(database_name)
    except MilvusException:
        assert database_client.list_databases() == databases_before
        return

    pytest.fail("Milvus Lite accepted upstream-invalid database name")


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "Upstream test_connect_not_existed_db rejects client construction for "
        "a missing database, while Milvus Lite currently constructs the client"
    ),
)
def test_client_constructor_rejects_missing_database(database_client, grpc_server):
    missing_database = f"missing_{id(database_client)}"
    databases_before = database_client.list_databases()
    new_client = None
    try:
        new_client = MilvusClient(
            uri=f"http://127.0.0.1:{grpc_server}",
            db_name=missing_database,
        )
    except MilvusException:
        assert database_client.list_databases() == databases_before
        return

    new_client.close()
    pytest.fail("Milvus Lite constructed a client for a missing database")
