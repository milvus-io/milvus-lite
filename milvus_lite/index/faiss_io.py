"""FAISS index persistence for Windows paths outside the active code page."""

import os

import faiss


def write_index(index: faiss.Index, path: str) -> None:
    # FAISS can fail to open a non-ASCII Windows path or silently use the
    # wrong file. Let Python open it and stream the usual FAISS format.
    if os.name == "nt" and not path.isascii():
        with open(path, "wb") as stream:
            faiss.write_index(index, faiss.PyCallbackIOWriter(stream.write))
    else:
        faiss.write_index(index, path)


def read_index(path: str) -> faiss.Index:
    if os.name == "nt" and not path.isascii():
        with open(path, "rb") as stream:
            return faiss.read_index(faiss.PyCallbackIOReader(stream.read))
    return faiss.read_index(path)
