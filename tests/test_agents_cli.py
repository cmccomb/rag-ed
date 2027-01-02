"""Exercise CLI dispatch without remote services."""

import sys
import zipfile

import pytest

from rag_ed.agents import self_querying, self_querying_retriever_agent, vanilla_rag


@pytest.mark.parametrize(
    "agent_type", ["vanilla", "self_querying", "self_querying_retriever"]
)
def test_cli_agents(monkeypatch, capsys, agent_type):
    calls = []

    def answer(query, **kwargs):
        calls.append(query)
        return "dummy answer"

    class DummyAgent:
        run = staticmethod(answer)

    monkeypatch.setattr(vanilla_rag, "one_step_retrieval", answer)
    monkeypatch.setattr(self_querying, "run_agent", answer)
    monkeypatch.setattr(
        self_querying_retriever_agent, "create_agent", lambda *args: DummyAgent()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vanilla-rag",
            "test",
            "--agent-type",
            agent_type,
            "--canvas",
            "c.imscc",
            "--piazza",
            "p.zip",
        ],
    )

    vanilla_rag.main()

    assert calls == ["test"]
    assert capsys.readouterr().out == "dummy answer\n"


def test_cli_graph_reads_related_archived_documents(monkeypatch, capsys, tmp_path):
    canvas_path = tmp_path / "course.imscc"
    piazza_path = tmp_path / "piazza.zip"
    with zipfile.ZipFile(canvas_path, "w") as canvas:
        canvas.writestr("lessons/01.txt", "First lesson")
        canvas.writestr("lessons/02.txt", "Second lesson")
    with zipfile.ZipFile(piazza_path, "w"):
        pass
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vanilla-rag",
            "canvas_0",
            "--agent-type",
            "graph",
            "--canvas",
            str(canvas_path),
            "--piazza",
            str(piazza_path),
        ],
    )

    vanilla_rag.main()

    assert capsys.readouterr().out == "Second lesson\n"
