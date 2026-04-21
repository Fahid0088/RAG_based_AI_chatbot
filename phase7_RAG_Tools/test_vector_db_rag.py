from __future__ import annotations

from pathlib import Path

from phase3_Conversation_Manager.conversation_manager import ConversationManager
from phase7_RAG_Tools.rag_engine import VectorRAGEngine


DOCS_DIR = Path(__file__).resolve().parent / "Docs"


def _build_engine(persist_dir: Path) -> VectorRAGEngine:
    engine = VectorRAGEngine(
        docs_dir=DOCS_DIR,
        persist_dir=persist_dir,
        collection_name="test_crafts_stationary_world_rag",
    )
    engine.build_index(force_rebuild=True)
    return engine


def test_vector_index_persists_and_loads() -> None:
    persist_dir = Path(__file__).resolve().parent / ".test_chroma_index"
    engine = _build_engine(persist_dir)
    initial_count = len(engine.chunks)

    assert initial_count >= 130
    assert engine._collection.count() == initial_count

    reloaded = VectorRAGEngine(
        docs_dir=DOCS_DIR,
        persist_dir=persist_dir,
        collection_name="test_crafts_stationary_world_rag",
    )
    reloaded._ensure_collection()
    assert reloaded._collection.count() == initial_count


def test_vector_retrieval_returns_relevant_stationery_doc() -> None:
    persist_dir = Path(__file__).resolve().parent / ".test_chroma_index_retrieve"
    engine = _build_engine(persist_dir)
    results = engine.retrieve("What is the wholesale price for Reynolds 045 ball pen?", top_k=5)

    assert results
    assert any(result.chunk.source_file == "Doc1.txt" for result in results)
    assert results[0].score > 0.22


def test_prompt_context_is_injected_into_chat_prompt() -> None:
    manager = ConversationManager()
    messages = manager.build_messages("Tell me the wholesale price for Reynolds pens and delivery rules")

    system_message = messages[0]["content"]
    assert "IMPORTANT RAG OVERRIDE FOR THIS TURN" in system_message
    assert "RAG RESPONSE POLICY (CLAUDE-STYLE)" in system_message
    assert "<retrieved_context" in system_message
    assert "Doc1.txt" in system_message


def test_non_stationery_query_does_not_inject_rag_context() -> None:
    manager = ConversationManager()
    messages = manager.build_messages("How do I paint a watercolor sunset?")

    system_message = messages[0]["content"]
    assert '<retrieved_context query="' not in system_message


def test_answer_returns_sources_and_context() -> None:
    persist_dir = Path(__file__).resolve().parent / ".test_chroma_index_answer"
    engine = _build_engine(persist_dir)
    result = engine.answer("Tell me about divider prices for office filing", top_k=4)

    assert result["sources"]
    assert "Source documents:" in result["answer"]
    assert "<retrieved_context" in result["context"]
    assert "<document" in result["context"]
