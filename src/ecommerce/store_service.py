"""SQLite-backed e-commerce persistence service for orders, products, accounts, tickets, and chat logs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import MOCK_DB_PATH, SQLITE_DB_PATH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS company (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL,
    in_stock INTEGER NOT NULL,
    stock_count INTEGER NOT NULL,
    warranty TEXT NOT NULL,
    specs TEXT NOT NULL,
    colors_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_email TEXT NOT NULL,
    item TEXT NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    total REAL NOT NULL,
    status TEXT NOT NULL,
    payment_status TEXT NOT NULL,
    carrier TEXT NOT NULL,
    tracking_number TEXT NOT NULL,
    estimated_delivery TEXT NOT NULL,
    shipping_address TEXT NOT NULL,
    cancellable INTEGER NOT NULL,
    refundable INTEGER NOT NULL,
    refund_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    email TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    name TEXT NOT NULL,
    tier TEXT NOT NULL,
    loyalty_points INTEGER NOT NULL,
    account_status TEXT NOT NULL,
    two_factor_enabled INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    intent TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    priority TEXT NOT NULL,
    order_id TEXT,
    email TEXT,
    summary TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_message TEXT NOT NULL,
    bot_reply TEXT NOT NULL,
    intent TEXT NOT NULL,
    intent_confidence REAL NOT NULL,
    sentiment TEXT NOT NULL,
    sentiment_confidence REAL NOT NULL,
    escalation_recommended INTEGER NOT NULL,
    out_of_scope INTEGER NOT NULL,
    ticket_id TEXT,
    created_at TEXT NOT NULL
);
"""


class StoreService:
    """Persistent SQLite e-commerce store seeded from mock_ecommerce_db.json."""

    def __init__(
        self,
        db_path: Path = MOCK_DB_PATH,
        sqlite_path: Path = SQLITE_DB_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._seed_data: Dict[str, Any] = json.loads(
            self.db_path.read_text(encoding="utf-8")
        )
        self._initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _initialize_database(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            existing = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            if existing == 0:
                self._insert_seed_data(conn)

    def _insert_seed_data(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO company (id, data_json) VALUES (1, ?)",
            (json.dumps(self._seed_data["company"]),),
        )
        for p in self._seed_data["products"].values():
            conn.execute(
                """
                INSERT OR REPLACE INTO products
                (sku, name, category, price, in_stock, stock_count, warranty, specs, colors_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p["sku"],
                    p["name"],
                    p["category"],
                    p["price"],
                    int(bool(p["in_stock"])),
                    p["stock_count"],
                    p["warranty"],
                    p["specs"],
                    json.dumps(p["colors"]),
                ),
            )
        for o in self._seed_data["orders"].values():
            conn.execute(
                """
                INSERT OR REPLACE INTO orders
                (order_id, customer_email, item, sku, quantity, total, status,
                 payment_status, carrier, tracking_number, estimated_delivery,
                 shipping_address, cancellable, refundable, refund_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    o["order_id"],
                    o["customer_email"],
                    o["item"],
                    o["sku"],
                    o["quantity"],
                    o["total"],
                    o["status"],
                    o["payment_status"],
                    o["carrier"],
                    o["tracking_number"],
                    o["estimated_delivery"],
                    o["shipping_address"],
                    int(bool(o["cancellable"])),
                    int(bool(o["refundable"])),
                    o["refund_status"],
                ),
            )
        for c in self._seed_data["customers"].values():
            conn.execute(
                """
                INSERT OR REPLACE INTO customers
                (email, customer_id, name, tier, loyalty_points, account_status, two_factor_enabled)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c["email"].lower(),
                    c["customer_id"],
                    c["name"],
                    c["tier"],
                    c["loyalty_points"],
                    c["account_status"],
                    int(bool(c["two_factor_enabled"])),
                ),
            )

    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["cancellable"] = bool(data["cancellable"])
        data["refundable"] = bool(data["refundable"])
        return data

    @staticmethod
    def _row_to_product(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["in_stock"] = bool(data["in_stock"])
        data["colors"] = json.loads(data.pop("colors_json"))
        return data

    @staticmethod
    def _row_to_customer(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["two_factor_enabled"] = bool(data["two_factor_enabled"])
        return data

    def reset(self) -> None:
        """Restore initial store state and clear session escalation tickets and chat logs."""
        with self._connect() as conn:
            for table in ("orders", "products", "customers", "company", "support_tickets", "chat_logs"):
                conn.execute(f"DELETE FROM {table}")
            self._insert_seed_data(conn)

    @property
    def company(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT data_json FROM company WHERE id = 1").fetchone()
            return json.loads(row["data_json"]) if row else self._seed_data["company"]

    def list_orders(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM orders ORDER BY order_id ASC").fetchall()
            return [self._row_to_order(r) for r in rows]

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),)
            ).fetchone()
            return self._row_to_order(row) if row else None

    def list_products(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM products ORDER BY sku ASC").fetchall()
            return [self._row_to_product(r) for r in rows]

    def get_product(self, sku: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE sku = ?", (sku.upper(),)
            ).fetchone()
            return self._row_to_product(row) if row else None

    def find_product_by_query(self, query: str) -> Optional[Dict[str, Any]]:
        lowered = query.lower()
        for product in self.list_products():
            name_words = [w for w in product["name"].lower().split() if len(w) > 3]
            if product["sku"].lower() in lowered or any(w in lowered for w in name_words):
                return product
        return None

    def get_customer(self, email: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE email = ?", (email.lower(),)
            ).fetchone()
            return self._row_to_customer(row) if row else None

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        order = self.get_order(order_id)
        if not order:
            return {"ok": False, "reason": "not_found"}
        if order["status"] == "Cancelled":
            return {"ok": False, "reason": "already_cancelled", "order": order}
        if not order.get("cancellable", False):
            return {"ok": False, "reason": "not_cancellable", "order": order}

        new_refund_status = (
            "Auto-Refund Initiated (3-5 business days)"
            if "Paid" in order["payment_status"]
            else order["refund_status"]
        )
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE orders
                SET status = ?, cancellable = 0, refund_status = ?
                WHERE order_id = ?
                """,
                ("Cancelled", new_refund_status, order["order_id"]),
            )
        updated = self.get_order(order["order_id"])
        return {"ok": True, "order": updated}

    def request_refund(self, order_id: str) -> Dict[str, Any]:
        order = self.get_order(order_id)
        if not order:
            return {"ok": False, "reason": "not_found"}
        if order.get("refund_status", "None") != "None":
            return {"ok": False, "reason": "already_requested", "order": order}
        if not order.get("refundable", False):
            return {"ok": False, "reason": "not_refundable", "order": order}

        ticket_num = 7000 + int(order_id.split("-")[-1])
        refund_status = f"Approved (Ticket RF-{ticket_num}, 3-5 business days)"
        with self._connect() as conn:
            conn.execute(
                "UPDATE orders SET refund_status = ? WHERE order_id = ?",
                (refund_status, order["order_id"]),
            )
        updated = self.get_order(order["order_id"])
        return {"ok": True, "ticket": f"RF-{ticket_num}", "order": updated}

    def unlock_customer_account(self, email: str) -> Dict[str, Any]:
        customer = self.get_customer(email)
        if not customer:
            return {"ok": False, "reason": "not_found"}
        if customer["account_status"] == "Active":
            return {"ok": True, "already_active": True, "customer": customer}

        new_status = "Active (Password Reset Link Sent)"
        with self._connect() as conn:
            conn.execute(
                "UPDATE customers SET account_status = ? WHERE email = ?",
                (new_status, customer["email"]),
            )
        updated = self.get_customer(customer["email"])
        return {"ok": True, "already_active": False, "customer": updated}

    def create_support_ticket(
        self,
        session_id: str,
        intent: str,
        sentiment: str,
        message: str,
        order_id: Optional[str] = None,
        email: Optional[str] = None,
        priority: str = "High",
    ) -> Dict[str, Any]:
        """Create and persist a human-agent escalation support ticket."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute("SELECT ticket_id FROM support_tickets").fetchall()
            max_num = 4000
            for row in rows:
                try:
                    max_num = max(max_num, int(row["ticket_id"].split("-")[-1]))
                except ValueError:
                    pass
            ticket_id = f"SUP-{max_num + 1}"
            ticket = {
                "ticket_id": ticket_id,
                "session_id": session_id,
                "intent": intent,
                "sentiment": sentiment,
                "priority": priority,
                "order_id": order_id,
                "email": email,
                "summary": message[:160],
                "status": "Queued for Specialist",
                "created_at": created_at,
            }
            conn.execute(
                """
                INSERT INTO support_tickets
                (ticket_id, session_id, intent, sentiment, priority, order_id, email, summary, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket["ticket_id"],
                    ticket["session_id"],
                    ticket["intent"],
                    ticket["sentiment"],
                    ticket["priority"],
                    ticket["order_id"],
                    ticket["email"],
                    ticket["summary"],
                    ticket["status"],
                    ticket["created_at"],
                ),
            )
        return ticket

    def list_tickets(self) -> List[Dict[str, Any]]:
        """Return all persisted escalation tickets (most recent first)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM support_tickets ORDER BY created_at DESC, ticket_id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def log_chat_turn(
        self,
        message_id: str,
        session_id: str,
        user_message: str,
        bot_reply: str,
        intent: str,
        intent_confidence: float,
        sentiment: str,
        sentiment_confidence: float,
        escalation_recommended: bool,
        out_of_scope: bool,
        ticket_id: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> None:
        """Persist a completed chat turn to the chat_logs table."""
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_logs
                (message_id, session_id, user_message, bot_reply, intent, intent_confidence,
                 sentiment, sentiment_confidence, escalation_recommended, out_of_scope, ticket_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    user_message,
                    bot_reply,
                    intent,
                    intent_confidence,
                    sentiment,
                    sentiment_confidence,
                    int(bool(escalation_recommended)),
                    int(bool(out_of_scope)),
                    ticket_id,
                    ts,
                ),
            )

    def list_chat_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return persisted chat logs (most recent first)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            logs = []
            for r in rows:
                item = dict(r)
                item["escalation_recommended"] = bool(item["escalation_recommended"])
                item["out_of_scope"] = bool(item["out_of_scope"])
                logs.append(item)
            return logs
