"""Exercise graph traversal and fused ranking with real archive loaders."""

import json
import sys
from zipfile import ZipFile, ZipInfo

from rag_ed.agents import vanilla_rag
from rag_ed.ui.app import run_query


def test_combined_archives_in_cli_and_ui(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    canvas = tmp_path / "course.imscc"
    piazza = tmp_path / "piazza.zip"

    with ZipFile(canvas, "w") as archive:
        entry = ZipInfo("lessons/calibration.txt", (2025, 10, 10, 0, 0, 0))
        archive.writestr(entry, "The calibration fixture is mounted to the workbench.")
    with ZipFile(piazza, "w") as archive:
        entry = ZipInfo("posts/calibration.json", (2025, 10, 11, 0, 0, 0))
        archive.writestr(
            entry,
            json.dumps(
                [
                    {
                        "id": "p1",
                        "thread_id": "p1",
                        "content": "How do I calibrate the fixture?",
                    },
                    {
                        "id": "p2",
                        "thread_id": "p1",
                        "parent_id": "p1",
                        "content": "Use the reference shim to align the probe.",
                    },
                ]
            ),
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vanilla-rag",
            "canvas_0",
            "--agent-type",
            "graph",
            "--graph-allowed-kinds",
            "same_stem",
            "--canvas",
            str(canvas),
            "--piazza",
            str(piazza),
        ],
    )
    vanilla_rag.main()
    graph_context = capsys.readouterr().out
    assert "reference shim" in graph_context

    status, rows, scores = run_query(
        "calibration fixture",
        str(canvas),
        str(piazza),
        mode="fused",
        offline=True,
        edge_weight_spec="thread_reply:3,same_stem:2",
        alpha=1.0,
        beta=1.0,
        k=5,
        depth=1,
        show_diagnostics=True,
    )
    assert status == "Retrieved 3 artifacts."
    assert len(rows) == len(scores) == 3
    assert [row[1] for row in rows] == [score["source"] for score in scores]
    assert [row[2] for row in rows] == [score["content_preview"] for score in scores]
    assert {row[1] for row in rows} == {
        f"{canvas}!/lessons/calibration.txt",
        f"{piazza}!/posts/calibration.json",
    }
    assert any(
        score["vector_component"] > 0 and score["graph_component"] > 0
        for score in scores
    )
