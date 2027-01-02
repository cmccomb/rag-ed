"""Simple one-step retrieval agent.

The module provides a thin wrapper around :class:`~rag_ed.retrievers.vectorstore`
to perform a single retrieval and answer a query. File paths are supplied by the
caller; no paths are hard coded within the module.
"""

from __future__ import annotations

import argparse
import os

import langchain_core.embeddings
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI

from rag_ed.embeddings import PassThroughEmbeddings
from rag_ed.retrievers.vectorstore import VectorStoreRetriever


def one_step_retrieval(
    query: str,
    *,
    canvas_path: str,
    piazza_path: str,
    pass_through: bool = False,
    embeddings: langchain_core.embeddings.Embeddings | None = None,
) -> str:
    """Answer ``query`` using a single retrieval step.

    Parameters
    ----------
    query:
        User question to answer.
    canvas_path:
        Path to a Canvas ``.imscc`` export.
    piazza_path:
        Path to a Piazza ``.zip`` export.
    pass_through:
        If ``True``, return retrieved documents directly instead of calling an
        LLM.
    embeddings:
        Optional embedding model. Defaults to offline pass-through embeddings
        in pass-through mode and OpenAI embeddings otherwise.

    Returns
    -------
    str
        The answer returned by the language model or concatenated documents
        when ``pass_through`` is ``True``.
    """

    if pass_through and embeddings is None:
        embeddings = PassThroughEmbeddings()

    retriever = VectorStoreRetriever(
        canvas_path=canvas_path,
        piazza_path=piazza_path,
        vector_store_type="in_memory",
        embeddings=embeddings,
    )
    if pass_through:
        docs = retriever.retrieve(query)
        return "\n".join(doc.page_content for doc in docs)
    qa = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(temperature=0.7, model="gpt-4o-mini"),
        chain_type="stuff",
        retriever=retriever,
    )
    return str(qa.invoke({"query": query})["result"])


def main() -> None:
    """CLI entry point for one-step retrieval."""
    parser = argparse.ArgumentParser(description="Run one-step retrieval")
    parser.add_argument("query", help="Query string")
    parser.add_argument("--canvas", required=True, help="Path to Canvas .imscc file")
    parser.add_argument("--piazza", required=True, help="Path to Piazza export .zip")
    parser.add_argument(
        "--pass-through",
        action="store_true",
        help="Return retrieved documents without calling the LLM.",
    )
    parser.add_argument(
        "--agent-type",
        choices=["vanilla", "self_querying", "self_querying_retriever", "graph"],
        default="vanilla",
        help="For graph retrieval, pass an artifact ID such as canvas_0 as the query.",
    )
    args = parser.parse_args()

    if args.agent_type == "vanilla":
        answer = one_step_retrieval(
            args.query,
            canvas_path=args.canvas,
            piazza_path=args.piazza,
            pass_through=args.pass_through,
        )
    elif args.agent_type == "self_querying":
        from rag_ed.agents.self_querying import run_agent

        os.environ["CANVAS_PATH"] = args.canvas
        os.environ["PIAZZA_PATH"] = args.piazza
        answer = run_agent(args.query)
    elif args.agent_type == "self_querying_retriever":
        from rag_ed.agents.self_querying_retriever_agent import create_agent

        answer = create_agent(args.canvas, args.piazza).run(args.query)
    else:
        from rag_ed.graphs import graph_from_canvas, graph_from_piazza
        from rag_ed.retrievers.graph import ArtifactNotFoundError, GraphRetriever

        graph = graph_from_canvas(args.canvas)
        graph.graph.update(graph_from_piazza(args.piazza).graph)
        try:
            documents = GraphRetriever(graph).retrieve(args.query)
        except ArtifactNotFoundError as error:
            parser.error(str(error))
        answer = "\n".join(doc.page_content for doc in documents)
    print(answer)


if __name__ == "__main__":
    main()
