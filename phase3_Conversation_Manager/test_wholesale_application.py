from __future__ import annotations

from pathlib import Path

from phase3_Conversation_Manager.conversation_manager import ConversationManager, STEP_FINAL_CONFIRM
from phase3_Conversation_Manager.wholesale_services import WholesaleCRMStore, WholesaleEmailService, WholesaleQuoteBuilder, WholesaleBillingCalculator


def test_billing_calculator_extracts_price_and_totals() -> None:
    calculator = WholesaleBillingCalculator()
    excerpt = "The Reynolds 045 ball pen retails between PKR 20–25 and can be purchased wholesale at PKR 12–15."

    unit_price = calculator.extract_unit_price(excerpt)
    assert unit_price == 22.5

    subtotal = calculator.calculate_total(100.0, shipping=10.0, tax=5.0)
    assert subtotal == 115.0


def test_quote_builder_uses_vector_context() -> None:
    from phase7_RAG_Tools.rag_engine import get_default_rag_engine

    engine = get_default_rag_engine()
    builder = WholesaleQuoteBuilder()
    retrieved = engine.retrieve("I need 20 boxes of A4 80 GSM paper", top_k=3)
    quote = builder.build_quote_from_retrieval("I need 20 boxes of A4 80 GSM paper", retrieved)

    assert quote is not None
    assert quote.subtotal > 0
    assert quote.source_documents
    assert any("Doc" in source for source in quote.source_documents)


def test_crm_and_email_are_written_during_order_confirmation(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    monkeypatch.setenv("ARTCRAFT_CEO_EMAIL", "ceo@crafts-stationary-world.example")

    manager = ConversationManager()
    manager._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")
    manager._email_service = WholesaleEmailService(outbox_dir=tmp_path / "outbox")
    manager._quote_builder = WholesaleQuoteBuilder()

    assert "May I have your full name" in manager.chat("place an order")
    assert "spelled" in manager.chat("Ali Khan").lower()
    assert "contact number" in manager.chat("yes")
    assert "phone number" in manager.chat("03001234567").lower()
    assert "email" in manager.chat("yes").lower()
    assert "email" in manager.chat("ali@example.com").lower()
    assert "shipping address" in manager.chat("yes").lower()
    assert "confirm your shipping address" in manager.chat("Office 14, Main Market, Lahore").lower()
    assert "build your order" in manager.chat("yes").lower()

    assert "correct" in manager.chat("I need 20 boxes of A4 80 GSM paper").lower()
    assert "add another" in manager.chat("yes").lower()
    assert "changes" in manager.chat("no").lower()
    assert "place this order" in manager.chat("no").lower()

    reply = manager.chat("yes")
    assert "Your order has been placed!" in reply
    assert manager.order_id is not None
    assert manager.order_id.startswith("CSW-")
    db_order = manager._crm.get_order(manager.order_id)
    assert db_order is not None
    assert db_order["shipping_address"] == "Office 14, Main Market, Lahore"

    outbox_files = list((tmp_path / "outbox").glob("*.eml"))
    assert len(outbox_files) >= 2
    message_text = outbox_files[0].read_text(encoding="utf-8")
    assert "Crafts Stationary World" in message_text


def test_cancel_before_placement_does_not_save_order(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    assert "May I have your full name" in manager.chat("place an order")
    reply = manager.chat("cancel")
    assert "has not been placed" in reply
    assert manager.order_step == 0
    assert manager.order_id is None


def test_cancel_confirmed_order_flow(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")

    manager = ConversationManager(session_id="session-cancel-test")
    manager._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")

    manager.chat("place an order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 12, Gulberg, Lahore")
    manager.chat("yes")
    manager.chat("I need 20 boxes of A4 80 GSM paper")
    manager.chat("yes")
    manager.chat("no")
    manager.chat("no")
    place_reply = manager.chat("yes")

    assert "Your order has been placed!" in place_reply
    order_id = manager.order_id
    assert order_id is not None

    cancel_prompt = manager.chat("cancel my order")
    assert "Are you sure you want to cancel order" in cancel_prompt

    cancel_reply = manager.chat("yes")
    assert "has been cancelled" in cancel_reply

    db_order = manager._crm.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "cancelled"


def test_duplicate_final_confirmation_does_not_create_second_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")

    manager = ConversationManager(session_id="session-idempotency")
    manager._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")

    manager.chat("place an order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 7, Blue Area, Islamabad")
    manager.chat("yes")
    manager.chat("I need 20 boxes of A4 80 GSM paper")
    manager.chat("yes")
    manager.chat("no")
    manager.chat("no")

    first_reply = manager.chat("yes")
    first_order_id = manager.order_id
    assert first_order_id is not None
    assert "Your order has been placed!" in first_reply

    # Simulate duplicate final confirmation retry for the same checkout.
    manager.order_step = STEP_FINAL_CONFIRM
    second_reply = manager.chat("yes")

    assert manager.order_id == first_order_id
    assert "Duplicate confirmation ignored" in second_reply
    orders = manager._crm.list_orders_for_session("session-idempotency", status="confirmed")
    assert len(orders) == 1


def test_rag_context_is_claude_style_and_grounded() -> None:
    manager = ConversationManager()
    messages = manager.build_messages("Tell me about Reynolds pens and delivery rules")
    system_message = messages[0]["content"]

    assert "RAG RESPONSE POLICY (CLAUDE-STYLE)" in system_message
    assert "<retrieved_context" in system_message
    assert "<document" in system_message
    assert "Doc1.txt" in system_message


def test_order_howto_returns_fixed_guide_without_starting_flow(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    reply = manager.chat("Can you tell me how to place order?")
    assert "Order process (quick steps):" in reply
    assert manager.order_step == 0


def test_non_explicit_order_phrase_prompts_start_command(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    reply = manager.chat("I want order")
    assert "When you are ready, say: start order" in reply
    assert manager.order_step == 0

    start_reply = manager.chat("start order")
    assert "May I have your full name" in start_reply


def test_name_confirmation_rejects_non_name_protest_text(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    manager.order_step = 2
    manager._pending_name = "Fahed Imran"

    reply = manager.chat("Are you mad?")
    assert "corrected name" in reply.lower() or "full name" in reply.lower()
    assert manager._pending_name == "Fahed Imran"


def test_name_confirmation_accepts_spelled_correction(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    manager.order_step = 2
    manager._pending_name = "Fahed Imran"

    reply = manager.chat("My name spelled as F-a-h-e-d Im-r-a-n")
    assert "is your name" in reply.lower() or "heard a correction" in reply.lower()


def test_add_more_accepts_direct_item_without_explicit_yes(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    manager = ConversationManager()

    manager.chat("start order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 1, Lahore")
    manager.chat("yes")

    manager.chat("add 2 boxes A4 paper")
    manager.chat("yes")
    assert manager.order_step == 11

    reply = manager.chat("1 glue")
    assert "correct" in reply.lower()


def test_item_phase_answers_inventory_query(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    manager = ConversationManager()

    manager.chat("start order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 22, Rawalpindi")
    manager.chat("yes")

    reply = manager.chat("Give me list of items you have")
    assert "common wholesale items" in reply.lower()
    assert "glue" in reply.lower()


def test_common_product_names_do_not_use_irrelevant_service_titles(monkeypatch) -> None:
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    manager = ConversationManager()

    manager.chat("start order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 22, Rawalpindi")
    manager.chat("yes")

    reply = manager.chat("add 10 sketch books")
    assert "sketchbook" in reply.lower()
    assert "custom printing services" not in reply.lower()
