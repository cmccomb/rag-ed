"""Explore vector, graph, and fused retrieval with the optional Gradio UI."""

from __future__ import annotations

import os
from typing import Any

from rag_ed.embeddings import PassThroughEmbeddings
from rag_ed.retrievers.factory import build_for_mode, parse_edge_weights
from rag_ed.retrievers.fusion import CombinedRetriever, FusionDiagnostics


def run_query(
    query: str,
    canvas_path: str,
    piazza_path: str,
    mode: str,
    offline: bool,
    edge_weight_spec: str,
    alpha: float,
    beta: float,
    k: int,
    depth: int,
    show_diagnostics: bool,
) -> tuple[str, list[list[Any]], list[FusionDiagnostics]]:
    """Run retrieval and return its context rows and optional score breakdown."""
    query = query.strip()
    if not query:
        return "Enter a query.", [], []

    embeddings = (
        PassThroughEmbeddings()
        if offline or not os.environ.get("OPENAI_API_KEY")
        else None
    )
    retriever, _ = build_for_mode(
        mode,
        canvas_path=canvas_path,
        piazza_path=piazza_path,
        embeddings=embeddings,
        edge_weights=parse_edge_weights(edge_weight_spec),
        alpha=alpha,
        beta=beta,
        k=k,
        max_graph_depth=depth,
    )
    diagnostics: list[FusionDiagnostics] = []
    if show_diagnostics and isinstance(retriever, CombinedRetriever):
        ranked = retriever.rank(query)
        docs = [hit.document for hit in ranked]
        diagnostics = [hit.diagnostics() for hit in ranked]
    else:
        docs = retriever.retrieve(query)

    rows = [
        [index, doc.metadata.get("source", ""), doc.page_content[:180]]
        for index, doc in enumerate(docs, start=1)
    ]
    return f"Retrieved {len(rows)} artifacts.", rows, diagnostics


def launch_app():
    """Build a local UI that previews retrieved archive content."""
    import gradio as gr

    def submit_query(*args):
        try:
            return run_query(*args)
        except (OSError, ValueError) as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="RAG Explorer", theme="soft") as demo:
        gr.Markdown("# RAG Explorer")

        with gr.Row():
            with gr.Column(scale=1):
                canvas_path = gr.Textbox(label="Canvas IMSCC path")
                piazza_path = gr.Textbox(label="Piazza ZIP path")
                query = gr.Textbox(
                    label="Query",
                    info="In graph mode use an artifact ID such as canvas_0.",
                )
                mode = gr.Dropdown(
                    ["vector", "graph", "fused"], value="vector", label="Mode"
                )
                offline = gr.Checkbox(value=True, label="Use offline embeddings")
                edge_weight_spec = gr.Textbox(
                    label="Edge weights", placeholder="same_stem:5,thread_reply:2"
                )
                with gr.Accordion("Fusion parameters", open=False):
                    alpha = gr.Number(value=1.0, label="Vector weight")
                    beta = gr.Number(value=1.0, label="Graph weight")
                    k = gr.Number(value=5, precision=0, label="Maximum results")
                    depth = gr.Number(value=1, precision=0, label="Graph depth")
                    show_diagnostics = gr.Checkbox(
                        value=True, label="Show fusion scores"
                    )
                submit = gr.Button("Run retrieval", variant="primary")
            with gr.Column(scale=2):
                status = gr.Markdown()
                context = gr.Dataframe(
                    headers=["Rank", "Source", "Preview"],
                    datatype=["number", "str", "str"],
                    interactive=False,
                    label="Context",
                )
                diagnostics = gr.JSON(label="Fusion scores")

        submit.click(
            fn=submit_query,
            inputs=[
                query,
                canvas_path,
                piazza_path,
                mode,
                offline,
                edge_weight_spec,
                alpha,
                beta,
                k,
                depth,
                show_diagnostics,
            ],
            outputs=[status, context, diagnostics],
        )
    return demo


if __name__ == "__main__":  # pragma: no cover - manual invocation
    launch_app().launch()
