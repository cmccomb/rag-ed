"""Shared utilities for loader modules."""

from __future__ import annotations

import os
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import List, TypeVar

from langchain_core.documents import Document

T = TypeVar("T")


def extract_zip(path: str) -> List[str]:
    """Extract ``path`` and return absolute paths of contained files.

    Parameters
    ----------
    path:
        Filesystem path to a ``.zip`` archive.

    Returns
    -------
    list[str]
        Paths to all files contained in the archive. The archive is extracted to
        a temporary directory, which is not automatically cleaned up.
    """
    temp_dir = tempfile.mkdtemp()
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(temp_dir)
    file_paths: list[str] = []
    for root, _, files in os.walk(temp_dir):
        for file in files:
            file_paths.append(os.path.join(root, file))
    return file_paths


def extract_zip_to_temp(zip_path: str, process: Callable[[str], T]) -> T:
    """Process the archive inside a temporary directory and remove it afterward."""
    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(directory)
        return process(directory)


def load_zip_documents(
    zip_path: str, load_files: Callable[[list[str]], list[Document]]
) -> list[Document]:
    """Load documents with stable citation paths and per-record artifact IDs."""
    archive_path = Path(zip_path).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        member_times = {
            member.filename: member.date_time for member in archive.infolist()
        }

    def load(directory: str) -> list[Document]:
        root = Path(directory).resolve()
        files = sorted(str(member) for member in root.rglob("*") if member.is_file())
        documents = load_files(files)
        records: Counter[str] = Counter()
        for document in documents:
            source = document.metadata.get("source")
            if isinstance(source, str) and Path(source).is_relative_to(root):
                relative = Path(source).relative_to(root).as_posix()
                document.metadata["source"] = f"{zip_path}!/{relative}"
                document.metadata["artifact_id"] = (
                    f"{archive_path}!/{relative}#{records[relative]}"
                )
                records[relative] += 1
                if "timestamp" not in document.metadata and relative in member_times:
                    document.metadata["timestamp"] = datetime(
                        *member_times[relative]
                    ).isoformat()
        return documents

    return extract_zip_to_temp(zip_path, load)
