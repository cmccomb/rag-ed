"""Piazza course loader."""

import json
import os
from pathlib import Path

import langchain_community.document_loaders
import langchain_core.document_loaders
import langchain_core.documents
from langchain_core.documents import Document
import tqdm

from .utils import load_zip_documents


class PiazzaLoader(langchain_core.document_loaders.BaseLoader):
    """Load documents from a Piazza export archive."""

    def __init__(self, file_path: str) -> None:
        """Create a loader for ``file_path``.

        Parameters
        ----------
        file_path:
            Path to the Piazza ``.zip`` export.
        """
        path = Path(file_path)
        if not path.is_file():
            msg = f"Piazza file '{file_path}' does not exist or is not a file."
            raise FileNotFoundError(msg)
        self.zipped_file_path = str(path)
        self.course = path.stem

    def load(self) -> list[langchain_core.documents.Document]:
        """Load all documents from the archive."""
        return load_zip_documents(self.zipped_file_path, self._load_files)

    def _load_files(
        self, list_of_files_to_load: list[str]
    ) -> list[langchain_core.documents.Document]:
        """
        Load the files from the list of files to load.

        Args:
            list_of_files_to_load (list): A list of file paths to load.

        Returns:
            list[Document]: A list of loaded documents.
        """
        loaded_documents = []
        for file_path in tqdm.tqdm(list_of_files_to_load):
            if os.path.isfile(file_path):
                file_extension = os.path.splitext(file_path)[1].lower()
                if file_extension == ".csv":
                    new_documents = langchain_community.document_loaders.CSVLoader(
                        file_path
                    ).load()
                elif file_extension == ".json":
                    new_documents = _read_json(Path(file_path))
                else:
                    continue  # Skip other file types

                for doc in new_documents:
                    doc.metadata.setdefault("source", file_path)
                    doc.metadata["course"] = self.course
                loaded_documents += new_documents
        return loaded_documents


def _read_json(path: Path) -> list[Document]:
    """Read Piazza post records while keeping other JSON exports searchable."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else [payload]
    documents = []
    for record in records:
        metadata = {"source": str(path)}
        content = None
        if isinstance(record, dict):
            content = record.get("content")
            for field, key in (
                ("id", "post_id"),
                ("thread_id", "thread_id"),
                ("parent_id", "parent_id"),
            ):
                value = record.get(field)
                if isinstance(value, (str, int)):
                    metadata[key] = str(value)
            timestamp = record.get("created")
            if isinstance(timestamp, str) and timestamp:
                metadata["timestamp"] = timestamp
        if not isinstance(content, str) or not content:
            content = json.dumps(record, ensure_ascii=False)
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


if __name__ == "__main__":
    # Example usage
    loader = PiazzaLoader("/Users/work/Downloads/mech2-piazza.zip")
    documents = loader.load()
    for doc in documents:
        print(doc)
