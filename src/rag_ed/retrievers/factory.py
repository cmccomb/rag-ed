"""Shared retriever construction for the command line and Gradio UI."""

from math import isfinite

from langchain_core.embeddings import Embeddings

from rag_ed.graphs import CourseGraph
from rag_ed.graphs.build import build_combined_graph
from rag_ed.retrievers.fusion import CombinedRetriever, FusionConfig
from rag_ed.retrievers.graph import GraphRetriever
from rag_ed.retrievers.vectorstore import VectorStoreRetriever


def parse_edge_weights(spec: str | None) -> dict[str, float]:
    """Parse comma-separated kind:weight pairs, skipping invalid entries."""
    weights: dict[str, float] = {}
    for token in (spec or "").split(","):
        kind, separator, value = token.partition(":")
        if not separator or not kind.strip():
            continue
        try:
            weight = float(value)
        except ValueError:
            continue
        if isfinite(weight):
            weights[kind.strip()] = weight
    return weights


def build_for_mode(
    mode: str,
    *,
    canvas_path: str,
    piazza_path: str,
    graph: CourseGraph | None = None,
    embeddings: Embeddings | None = None,
    edge_weights: dict[str, float] | None = None,
    allowed_kinds: set[str] | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    k: int = 5,
    max_graph_depth: int = 1,
) -> tuple[
    VectorStoreRetriever | GraphRetriever | CombinedRetriever, CourseGraph | None
]:
    """Build the selected retriever and return its graph when applicable."""
    if mode not in {"vector", "graph", "fused"}:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    if mode == "vector":
        return (
            VectorStoreRetriever(
                canvas_path,
                piazza_path,
                vector_store_type="in_memory",
                embeddings=embeddings,
                k=k,
            ),
            None,
        )

    if graph is None:
        graph = build_combined_graph(canvas_path, piazza_path)
    graph_retriever = GraphRetriever(
        graph,
        max_depth=max_graph_depth,
        allowed_kinds=allowed_kinds,
        edge_weights=edge_weights,
    )
    if mode == "graph":
        return graph_retriever, graph

    config = FusionConfig(alpha=alpha, beta=beta, k=k, max_graph_depth=max_graph_depth)
    vector = VectorStoreRetriever(
        canvas_path,
        piazza_path,
        vector_store_type="in_memory",
        embeddings=embeddings,
        k=k,
    )
    return (
        CombinedRetriever(
            vector_retriever=vector, graph_retriever=graph_retriever, config=config
        ),
        graph,
    )
