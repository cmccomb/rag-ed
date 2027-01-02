"""Retrieve documents by traversing a course graph."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_ed.graphs import CourseGraph


class ArtifactNotFoundError(KeyError, ValueError):
    """The requested starting artifact does not exist."""


def artifact_key(document: Document) -> tuple[str, str, str]:
    """Identify archive records, including chunks made from the same record."""
    identifier = document.metadata.get("artifact_id") or document.id
    if identifier is not None:
        return ("id", str(identifier), "")
    return ("document", str(document.metadata.get("source", "")), document.page_content)


class GraphRetriever(BaseRetriever):
    """Find artifacts connected by directed course relationships.

    Use ``allowed_kinds`` to select edge kinds and ``edge_weights`` to override
    their default weight of one. Results are ordered by weight and node ID.
    """

    def __init__(
        self,
        course_graph: CourseGraph,
        *,
        max_depth: int = 1,
        allowed_kinds: set[str] | None = None,
        edge_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self._graph = course_graph
        self._max_depth = max_depth
        self._allowed_kinds = allowed_kinds
        self._edge_weights = edge_weights or {}

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return self.retrieve(query)

    def retrieve_with_scores(
        self, artifact_id: str, *, max_depth: int | None = None
    ) -> list[tuple[Document, float]]:
        """Return neighbors and their highest reachable incoming edge weight."""
        graph = self._graph.graph
        if artifact_id not in graph:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' not found in course graph"
            )
        depth = self._max_depth if max_depth is None else max_depth
        if depth < 0:
            raise ValueError("max_depth must be non-negative")

        visited = {artifact_id}
        scores: dict[str, float] = {}
        queue = deque([(artifact_id, 0)])
        while queue:
            node, distance = queue.popleft()
            if distance >= depth:
                continue
            for neighbor, attributes in graph[node].items():
                kind = attributes.get("kind", "")
                if self._allowed_kinds is not None and kind not in self._allowed_kinds:
                    continue
                if neighbor == artifact_id:
                    continue
                weight = self._edge_weights.get(kind, 1.0)
                scores[neighbor] = max(weight, scores.get(neighbor, weight))
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, distance + 1))

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(graph.nodes[node]["document"], score) for node, score in ranked]

    def retrieve(
        self, artifact_id: str, *, max_depth: int | None = None
    ) -> list[Document]:
        """Return the documents connected to an explicit artifact ID."""
        return [
            doc
            for doc, _ in self.retrieve_with_scores(artifact_id, max_depth=max_depth)
        ]

    def related_with_scores(
        self, query: str, vector_matches: Iterable[Document], *, max_depth: int
    ) -> Iterator[tuple[Document, float]]:
        """Follow an explicit graph ID or start from matches in the vector index."""
        graph = self._graph.graph
        if query in graph:
            yield from self.retrieve_with_scores(query, max_depth=max_depth)
            return

        keys = {artifact_key(document) for document in vector_matches}
        for node, data in graph.nodes(data=True):
            if artifact_key(data["document"]) in keys:
                yield from self.retrieve_with_scores(node, max_depth=max_depth)
