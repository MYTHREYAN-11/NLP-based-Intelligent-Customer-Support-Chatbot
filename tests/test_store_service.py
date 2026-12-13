"""Unit tests for SQLite-backed e-commerce store operations."""

from pathlib import Path

from src.ecommerce.store_service import StoreService


def test_cancel_processing_order_succeeds(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = StoreService(sqlite_path=db_file)
    res = store.cancel_order("ORD-1002")
    assert res["ok"] is True
    assert res["order"]["status"] == "Cancelled"
    assert "Auto-Refund Initiated" in res["order"]["refund_status"]

    # Verify persistence across fresh StoreService instance (simulated restart)
    reloaded = StoreService(sqlite_path=db_file)
    assert reloaded.get_order("ORD-1002")["status"] == "Cancelled"


def test_cancel_in_transit_order_rejected(tmp_path: Path) -> None:
    store = StoreService(sqlite_path=tmp_path / "test.db")
    res = store.cancel_order("ORD-1001")
    assert res["ok"] is False
    assert res["reason"] == "not_cancellable"


def test_refund_delivered_order_succeeds(tmp_path: Path) -> None:
    store = StoreService(sqlite_path=tmp_path / "test.db")
    res = store.request_refund("ORD-1004")
    assert res["ok"] is True
    assert res["ticket"] == "RF-8004"


def test_unlock_locked_customer_account(tmp_path: Path) -> None:
    store = StoreService(sqlite_path=tmp_path / "test.db")
    res = store.unlock_customer_account("priya.sharma@example.com")
    assert res["ok"] is True
    assert res["already_active"] is False
    assert "Active" in res["customer"]["account_status"]


def test_create_support_ticket_chat_log_and_reset(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = StoreService(sqlite_path=db_file)
    ticket = store.create_support_ticket(
        session_id="sess-1",
        intent="Delivery Enquiry",
        sentiment="Negative",
        message="My package is delayed!",
        order_id="ORD-1003",
    )
    assert ticket["ticket_id"] == "SUP-4001"
    store.log_chat_turn(
        message_id="msg-1",
        session_id="sess-1",
        user_message="My package is delayed!",
        bot_reply="Checking ORD-1003",
        intent="Delivery Enquiry",
        intent_confidence=0.91,
        sentiment="Negative",
        sentiment_confidence=0.88,
        escalation_recommended=True,
        out_of_scope=False,
        ticket_id="SUP-4001",
    )

    reloaded = StoreService(sqlite_path=db_file)
    assert len(reloaded.list_tickets()) == 1
    assert len(reloaded.list_chat_logs()) == 1
    assert reloaded.list_chat_logs()[0]["ticket_id"] == "SUP-4001"

    reloaded.reset()
    assert reloaded.list_tickets() == []
    assert reloaded.list_chat_logs() == []
