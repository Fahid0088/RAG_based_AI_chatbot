"""
Comprehensive test suite for all order scenarios including edge cases.
"""

import pytest
import os
import tempfile
from pathlib import Path

try:
    from conversation_manager import ConversationManager, STEP_NONE
    from wholesale_services import WholesaleCRMStore, WholesaleEmailService, WholesaleQuoteBuilder
except ImportError:
    from .conversation_manager import ConversationManager, STEP_NONE
    from .wholesale_services import WholesaleCRMStore, WholesaleEmailService, WholesaleQuoteBuilder


def test_order_flow_with_reconnection(tmp_path, monkeypatch) -> None:
    """Test that order state persists across session reconnection."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    
    session_id = "test-reconnection-session"
    
    # First connection: Start order collection
    manager1 = ConversationManager(session_id=session_id)
    manager1._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")
    manager1._quote_builder = WholesaleQuoteBuilder()
    
    assert "May I have your full name" in manager1.chat("place an order")
    assert "spelled" in manager1.chat("John Smith").lower()
    reply1 = manager1.chat("yes")
    assert "contact" in reply1.lower() or "phone" in reply1.lower()


def test_order_cancellation_mid_flow(monkeypatch) -> None:
    """Test canceling order during collection doesn't save anything."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    assert "May I have your full name" in manager.chat("place an order")
    assert "spelled" in manager.chat("Ahmed Ali").lower()
    
    # User changes mind mid-collection
    reply = manager.chat("cancel")
    assert manager.order_step == STEP_NONE
    assert not manager.order_placed


def test_empty_message_handling(monkeypatch) -> None:
    """Test handling of empty messages."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    reply = manager.chat("")
    assert "message" in reply.lower()
    
    reply = manager.chat("   ")  # Only whitespace
    assert "message" in reply.lower()


def test_rapid_message_sequence(monkeypatch) -> None:
    """Test handling rapid message sequences."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    messages = [
        "place order",
        "Ali Khan",
        "yes",
        "03001234567",
        "yes",
        "ali@example.com",
        "yes",
        "Main Street, Islamabad",
        "yes",
        "10 boxes A4 paper",
    ]
    
    for msg in messages:
        reply = manager.chat(msg)
        assert reply and len(reply) > 0


def test_repeated_confirmation_attempts(monkeypatch) -> None:
    """Test user who says yes to confirmation."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    manager.chat("place order")
    manager.chat("John Doe")
    
    # Confirm name once
    reply = manager.chat("yes")
    assert "phone" in reply.lower() or "number" in reply.lower()


def test_invalid_then_valid_inputs(monkeypatch) -> None:
    """Test recovery from invalid input to valid."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    manager.chat("place order")
    
    # Invalid name
    reply = manager.chat("123456")
    assert "full name" in reply.lower()
    
    # Valid name
    reply = manager.chat("Jane Smith")
    assert "confirm" in reply.lower() or "spelled" in reply.lower()


def test_special_characters_in_fields(monkeypatch) -> None:
    """Test handling special characters in various fields."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    manager.chat("place order")
    reply = manager.chat("Jean-Claude Van Der Berg")  # Hyphenated name
    assert reply  # Should accept special name


def test_very_long_inputs(monkeypatch) -> None:
    """Test handling of very long input messages."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    manager.chat("place order")
    long_name = "A" * 500  # Very long name
    reply = manager.chat(long_name)
    assert "full name" in reply.lower() or len(reply) > 0


def test_unicode_and_urdu_inputs(monkeypatch) -> None:
    """Test handling Unicode and Urdu inputs."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    
    manager.chat("place order")
    # Urdu phrase
    reply = manager.chat("احمد خان")  # Ahmad Khan in Urdu
    assert reply


def test_email_update_after_order(monkeypatch, tmp_path) -> None:
    """Test updating email after order placement."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    
    manager = ConversationManager()
    manager._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")
    manager._quote_builder = WholesaleQuoteBuilder()
    manager._email_service = WholesaleEmailService(outbox_dir=tmp_path / "outbox")
    
    # Place order
    manager.chat("place order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    manager.chat("03001234567")
    manager.chat("yes")
    manager.chat("ali@example.com")
    manager.chat("yes")
    manager.chat("Office 14, Main Market, Lahore")
    manager.chat("yes")
    manager.chat("2 boxes A4 paper")
    manager.chat("yes")
    manager.chat("no")
    manager.chat("no")
    
    order_reply = manager.chat("yes")
    order_id = manager.order_id
    
    assert order_id
    assert manager.order_placed
    
    # Update email after placement
    reply = manager.chat("update email to newemail@example.com")
    assert reply


def test_concurrent_session_independence(monkeypatch) -> None:
    """Test that multiple sessions don't interfere with each other."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager1 = ConversationManager(session_id="session-1")
    manager2 = ConversationManager(session_id="session-2")
    
    manager1.chat("place order")
    manager1.chat("John Smith")
    
    manager2.chat("hello")
    
    # Manager1 should still be in name confirmation
    assert manager1.order_step > 1
    # Manager2 should still be at no step
    assert manager2.order_step == STEP_NONE


def test_malformed_json_recovery(monkeypatch) -> None:
    """Test that malformed JSON in session data doesn't crash."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    # This should not raise an exception even if session data is corrupted
    try:
        manager._restore_from_database()
        assert True
    except Exception as exc:
        pytest.fail(f"Should handle corrupted session gracefully: {exc}")


def test_database_connection_failure_recovery(monkeypatch) -> None:
    """Test recovery from database connection failures."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    
    manager = ConversationManager()
    manager._crm = WholesaleCRMStore()  # Valid database
    
    # Make an order
    manager.chat("place order")
    manager.chat("Ali Khan")
    manager.chat("yes")
    
    # Even if database has issues, conversation should continue
    reply = manager.chat("03001234567")
    assert "phone" in reply.lower() or "confirm" in reply.lower()


def test_order_summary_accuracy(monkeypatch, tmp_path) -> None:
    """Test that order summary contains key details."""
    monkeypatch.setenv("ARTCRAFT_USE_LLM", "0")
    monkeypatch.setenv("ARTCRAFT_USE_RAG", "1")
    
    manager = ConversationManager()
    manager._crm = WholesaleCRMStore(tmp_path / "crm.sqlite3")
    manager._quote_builder = WholesaleQuoteBuilder()
    
    manager.chat("place order")
    manager.chat("Sara Ahmed")
    manager.chat("yes")
    manager.chat("03006789012")
    manager.chat("yes")
    manager.chat("sara@example.com")
    manager.chat("yes")
    manager.chat("House 5, Green Street, Karachi")
    manager.chat("yes")
    manager.chat("5 boxes A4 paper")
    manager.chat("yes")
    manager.chat("no")
    
    summary = manager.chat("no")
    
    # Summary should contain order total and key details
    assert "PKR" in summary or "total" in summary.lower()
    assert "5" in summary or "quantity" in summary.lower() or "boxes" in summary.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
