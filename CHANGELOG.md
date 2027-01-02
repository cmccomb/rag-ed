# Changelog

## [Unreleased]

## [0.1.3] - 2027-01-02

- Build a combined graph from Canvas and Piazza archives, including Piazza reply links.
- Add fused retrieval that expands vector matches through the graph and ranks each archive artifact once.
- Add an optional Gradio explorer for offline retrieval, source previews, and fusion scores.
- Keep citations tied to their archive members after cleaning up temporary files.

## [0.1.2] - 2027-01-02
### Added
- First public PyPI release, with wheel and source distributions.
- Expanded README with detailed usage instructions and CI badge.
- Piazza API loader using the unofficial `piazza-api` library.

### Fixed
- Updated LangChain integrations so the package and CLI work in a clean install.
- Verified offline retrieval from Canvas and Piazza archives.

## [0.1.1] - 2025-08-26
### Removed
- Dropped PowerPoint (.ppt/.pptx) support to simplify dependencies.

### Added
- CI now runs ruff, black, mypy, pytest, and pip-audit.

