from __future__ import annotations

from pathlib import Path

from phase7_RAG_Tools.rag_engine import StationeryRAG


def _build_engine() -> StationeryRAG:
    docs_dir = Path(__file__).resolve().parent / "Docs"
    engine = StationeryRAG(docs_dir=docs_dir)
    engine.build_index()
    return engine


def test_index_builds_with_all_docs_available() -> None:
    engine = _build_engine()
    assert len(engine.chunks) >= 130
    assert engine.avg_doc_length > 0


def test_retrieval_finds_reynolds_document() -> None:
    engine = _build_engine()
    results = engine.retrieve("What is wholesale price for Reynolds 045 ball pen?", top_k=5)
    source_files = [r.chunk.source_file for r in results]
    assert "Doc1.txt" in source_files


def test_answer_contains_business_context_and_sources() -> None:
    engine = _build_engine()
    result = engine.answer("Tell me about divider prices for office filing", top_k=4)
    answer = result["answer"].lower()

    assert "crafts stationary world" in answer
    assert "source documents:" in answer
    assert any(src.startswith("Doc") for src in result["sources"])


def test_no_match_query_returns_safe_fallback() -> None:
    engine = _build_engine()
    result = engine.answer("quantum entanglement of stars and galaxies", top_k=4)
    answer = result["answer"].lower()

    assert "could not find a direct match" in answer
    assert result["sources"] == []
