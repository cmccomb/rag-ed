# rag-ed

[![CI](https://github.com/cmccomb/rag-ed/actions/workflows/ci.yml/badge.svg)](https://github.com/cmccomb/rag-ed/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/rag_ed)](https://pypi.org/project/rag-ed/)
[![Total PyPI downloads](https://img.shields.io/pepy/dt/rag-ed?label=PyPI%20downloads)](https://pepy.tech/projects/rag-ed)
[![Python versions](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fcmccomb%2Frag-ed%2Fmain%2Fpyproject.toml)](https://pypi.org/project/rag-ed/)
[![License](https://img.shields.io/github/license/cmccomb/rag-ed)](https://github.com/cmccomb/rag-ed/blob/main/LICENSE)

## What & Why

**rag-ed** offers utilities and examples for building retrieval-augmented applications. It focuses on simple, composable pieces so you can experiment with RAG pipelines that combine course content from Canvas and Piazza archives.

## Quickstart

```bash
pip install rag-ed
vanilla-rag --canvas path/to/export.imscc --piazza path/to/export.zip "What is due next week?"
# run offline and return retrieved documents
vanilla-rag --pass-through --canvas path/to/export.imscc --piazza path/to/export.zip "Piazza"
```

Use Python 3.11 through 3.14. Set `OPENAI_API_KEY` for generated answers.
The `--pass-through` mode runs without credentials.

For Canvas PDF attachments, install `rag-ed[pdf]`. For the Chroma vector store,
install `rag-ed[chroma]`.

For graph traversal, use `--agent-type graph` and pass an artifact ID as the query, such as `canvas_0` or `piazza_0`. This mode runs without an API key. Archive sources use the form `archive!/member` so they remain identifiable after extraction is cleaned up.

## Combined graph and fusion

Fused retrieval starts graph traversal from the vector matches and combines
the two scores for each archive artifact. Use an artifact ID such as
`canvas_0` for graph-only traversal.

```bash
vanilla-rag --canvas course.imscc --piazza piazza.zip --retrieval-mode fused --pass-through "calibration"
vanilla-rag --canvas course.imscc --piazza piazza.zip --agent-type graph canvas_0
```

From a checkout, install the optional UI to see source previews and fusion scores. It uses local
embeddings by default and runs without an API key.

```bash
pip install '.[ui]'
python -m rag_ed.ui.app
```

## Examples

```python
from rag_ed.agents.vanilla_rag import one_step_retrieval

answer = one_step_retrieval(
    "What topics are covered in week 2?",
    canvas_path="course.imscc",
    piazza_path="piazza.zip",
)
print(answer)

# offline pass-through mode
from rag_ed.embeddings import PassThroughEmbeddings

docs = one_step_retrieval(
    "Piazza",
    canvas_path="course.imscc",
    piazza_path="piazza.zip",
    pass_through=True,
    embeddings=PassThroughEmbeddings(),
)
print(docs)
```

```python
from rag_ed.loaders.piazza_api import PiazzaAPILoader

posts = PiazzaAPILoader("network_id", email="user@example.com", password="pw").load()
```

```python
from langchain_core.documents import Document
from rag_ed.graphs import CourseGraph
from rag_ed.retrievers.graph import GraphRetriever

graph = CourseGraph()
graph.add_artifact("a", Document(page_content="A"))
graph.add_artifact("b", Document(page_content="B"))
graph.add_relationship("a", "b")
retriever = GraphRetriever(graph)
retriever.retrieve("a")  # returns [Document(page_content="B")]
```

## Config

- **Canvas export**: `.imscc` archive of your course.
- **Piazza export**: `.zip` archive downloaded from Piazza.
- **OPENAI_API_KEY**: authentication token for OpenAI's API.
- **PIAZZA_API_EMAIL / PIAZZA_API_PASSWORD**: credentials for the Piazza API loader.

## CLI / API Reference

### `vanilla-rag`

```
usage: vanilla-rag [-h] --canvas CANVAS --piazza PIAZZA query
```

Runs a single-step retrieval using the provided Canvas and Piazza data.

### Python API

`one_step_retrieval(query, *, canvas_path, piazza_path) -> str`

## Development

```bash
git clone https://github.com/cmccomb/rag-ed.git
cd rag-ed
pip install .[dev]
pre-commit install
pre-commit run --files <paths>
pytest
```

## Troubleshooting

- Verify the OpenAI API key is set and valid.
- Ensure the Canvas and Piazza archives are unmodified downloads.
- Run `pip install .[dev]` to obtain all required dependencies.

## License

rag-ed is released under the [MIT License](LICENSE).

