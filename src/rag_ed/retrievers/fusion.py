"""Rank archive artifacts using reciprocal vector rank and weighted graph links."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TypedDict

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .graph import GraphRetriever, artifact_key


@dataclass(frozen=True)
class FusionConfig:
    """Set scoring weights, traversal depth, and the final result count."""

    alpha: float = 1.0
    beta: float = 1.0
    max_graph_depth: int = 1
    k: int = 5

    def __post_init__(self) -> None:
        if not all(
            isfinite(weight) and weight >= 0 for weight in (self.alpha, self.beta)
        ):
            raise ValueError("alpha and beta must be finite and non-negative")
        if self.max_graph_depth < 0 or self.k < 1:
            raise ValueError("graph depth must be non-negative and k must be positive")


class FusionDiagnostics(TypedDict):
    """JSON-compatible breakdown of a ranked artifact's score."""

    source: str
    content_preview: str
    vector_component: float
    graph_component: float
    score: float


@dataclass
class RankedArtifact:
    """The representative document and both contributions to its score."""

    document: Document
    vector_component: float = 0.0
    graph_component: float | None = None
    from_vector: bool = False

    @property
    def score(self) -> float:
        return self.vector_component + (self.graph_component or 0.0)

    def diagnostics(self) -> FusionDiagnostics:
        return {
            "source": str(self.document.metadata.get("source", "")),
            "content_preview": self.document.page_content[:200],
            "vector_component": self.vector_component,
            "graph_component": self.graph_component or 0.0,
            "score": self.score,
        }


class CombinedRetriever(BaseRetriever):
    """Expand vector matches into graph neighbors and rank unique artifacts."""

    def __init__(
        self,
        *,
        vector_retriever: BaseRetriever,
        graph_retriever: GraphRetriever,
        config: FusionConfig | None = None,
    ) -> None:
        super().__init__()
        self._vector = vector_retriever
        self._graph = graph_retriever
        self._config = config or FusionConfig()

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.retrieve(query)

    def rank(self, query: str) -> list[RankedArtifact]:
        """Return one ranked entry per artifact, using the best vector chunk."""
        hits: dict[tuple[str, str, str], RankedArtifact] = {}
        for doc in self._vector.invoke(query):
            key = artifact_key(doc)
            if key not in hits:
                hits[key] = RankedArtifact(
                    document=doc,
                    vector_component=self._config.alpha / (1 + len(hits)),
                    from_vector=True,
                )

        neighbors = self._graph.related_with_scores(
            query,
            [hit.document for hit in hits.values()],
            max_depth=self._config.max_graph_depth,
        )
        for doc, weight in neighbors:
            hit = hits.setdefault(artifact_key(doc), RankedArtifact(document=doc))
            contribution = self._config.beta * weight
            previous = hit.graph_component
            hit.graph_component = (
                contribution if previous is None else max(previous, contribution)
            )

        def order(hit: RankedArtifact) -> tuple[float, bool, str, tuple[str, str, str]]:
            source = str(hit.document.metadata.get("source", ""))
            return (-hit.score, not hit.from_vector, source, artifact_key(hit.document))

        return sorted(hits.values(), key=order)[: self._config.k]

    def retrieve(self, query: str) -> list[Document]:
        """Return documents ordered by their combined scores."""
        return [hit.document for hit in self.rank(query)]

    def retrieve_with_diagnostics(self, query: str) -> list[FusionDiagnostics]:
        """Explain the same ranking used to return context documents."""
        return [hit.diagnostics() for hit in self.rank(query)]
