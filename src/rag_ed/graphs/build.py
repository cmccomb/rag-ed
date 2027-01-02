"""Build a course graph spanning both archive sources."""

from rag_ed.graphs.course import CourseGraph
from rag_ed.graphs.generation import _graph_from_artifacts
from rag_ed.loaders.canvas import CanvasLoader
from rag_ed.loaders.piazza import PiazzaLoader


def build_combined_graph(canvas_path: str, piazza_path: str) -> CourseGraph:
    """Load both archives and build relationships across their artifacts."""
    archives = (
        ("canvas", CanvasLoader(canvas_path).load()),
        ("piazza", PiazzaLoader(piazza_path).load()),
    )
    return _graph_from_artifacts(
        (f"{platform}_{index}", document)
        for platform, documents in archives
        for index, document in enumerate(documents)
    )
