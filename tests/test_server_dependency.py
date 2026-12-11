"""Tests for optional pymilvus dependency handling in the gRPC server."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from milvus_lite.adapter.grpc import server as grpc_server


def test_pyproject_declares_server_extra_without_circular_core_dep():
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    core_deps = data["project"]["dependencies"]
    assert not any(dep.startswith("pymilvus") for dep in core_deps)

    server_extra = data["project"]["optional-dependencies"]["server"]
    assert any(dep.startswith("pymilvus") for dep in server_extra)


def test_run_server_missing_pymilvus_raises_actionable_import_error(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(sys.modules, "pymilvus", None)
    monkeypatch.setitem(sys.modules, "pymilvus.grpc_gen", None)

    data_dir = tmp_path / "data"
    with pytest.raises(ImportError, match=r"milvus-lite\[server\]"):
        grpc_server.run_server(str(data_dir))

    assert not data_dir.exists()


def test_start_server_in_thread_missing_pymilvus_raises_actionable_import_error(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(sys.modules, "pymilvus", None)
    monkeypatch.setitem(sys.modules, "pymilvus.grpc_gen", None)

    data_dir = tmp_path / "data"
    with pytest.raises(ImportError, match=r"pymilvus\[milvus-lite\]"):
        grpc_server.start_server_in_thread(str(data_dir))

    assert not data_dir.exists()


def test_cmdline_import_works_without_pymilvus():
    code = (
        "import sys\n"
        "class _BlockPyMilvus:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'pymilvus' or fullname.startswith('pymilvus.'):\n"
        "            raise ModuleNotFoundError(f'No module named {fullname!r}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPyMilvus())\n"
        "from milvus_lite import cmdline\n"
        "parser = cmdline.build_parser()\n"
        "args = parser.parse_args(['server', '--data-dir', '/tmp/d'])\n"
        "assert args.command == 'server'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
