"""Unit tests for text preprocessing and entity extraction."""

from src.nlp.preprocessing import clean_text, extract_entities


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  Where   is\nmy\torder?  ") == "Where is my order?"
    assert clean_text("") == ""


def test_extract_entities_finds_order_sku_and_email() -> None:
    entities = extract_entities(
        "Check ORD-1001 for SKU-101 and email Alex.Morgan@example.com"
    )
    assert entities.order_id == "ORD-1001"
    assert entities.sku == "SKU-101"
    assert entities.email == "alex.morgan@example.com"


def test_extract_entities_maps_product_aliases() -> None:
    entities = extract_entities("Tell me about the Pulse Smartwatch battery life")
    assert entities.sku == "SKU-102"
    assert "smartwatch" in entities.product_keywords
