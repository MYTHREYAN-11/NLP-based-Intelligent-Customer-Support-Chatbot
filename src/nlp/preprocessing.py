"""Text preprocessing and lightweight entity extraction for customer support messages."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


ORDER_ID_PATTERN = re.compile(r"\b(ORD-\d{3,6}|#\d{4,6})\b", re.IGNORECASE)
SKU_PATTERN = re.compile(r"\b(SKU-\d{3,5})\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

PRODUCT_ALIASES: Dict[str, str] = {
    "headphone": "SKU-101",
    "headphones": "SKU-101",
    "headset": "SKU-101",
    "nova anc": "SKU-101",
    "earbuds": "SKU-101",
    "smartwatch": "SKU-102",
    "smart watch": "SKU-102",
    "watch": "SKU-102",
    "pulse": "SKU-102",
    "desk": "SKU-103",
    "standing desk": "SKU-103",
    "ergorise": "SKU-103",
    "shoes": "SKU-104",
    "sneakers": "SKU-104",
    "running shoes": "SKU-104",
    "cloudstride": "SKU-104",
}


@dataclass
class ExtractedEntities:
    """Structured entities extracted from a customer message."""

    order_id: Optional[str] = None
    sku: Optional[str] = None
    email: Optional[str] = None
    product_keywords: List[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters while preserving punctuation."""
    if not text:
        return ""
    normalized = re.sub(r"[\r\n\t]+", " ", text)
    normalized = re.sub(r"\s{2,}", " ", normalized)
    return normalized.strip()


def extract_entities(text: str) -> ExtractedEntities:
    """Extract order IDs, product SKUs, emails, and product references from text."""
    cleaned = clean_text(text)
    lowered = cleaned.lower()

    order_id = None
    order_match = ORDER_ID_PATTERN.search(cleaned)
    if order_match:
        raw_id = order_match.group(1).upper()
        order_id = raw_id if raw_id.startswith("ORD-") else f"ORD-{raw_id.lstrip('#')}"

    sku = None
    sku_match = SKU_PATTERN.search(cleaned)
    if sku_match:
        sku = sku_match.group(1).upper()

    email = None
    email_match = EMAIL_PATTERN.search(cleaned)
    if email_match:
        email = email_match.group(0).lower()

    matched_keywords: List[str] = []
    for alias, mapped_sku in PRODUCT_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            matched_keywords.append(alias)
            if sku is None:
                sku = mapped_sku

    return ExtractedEntities(
        order_id=order_id,
        sku=sku,
        email=email,
        product_keywords=matched_keywords,
    )
