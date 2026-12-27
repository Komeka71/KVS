"""Simple router that picks which Extractor to run on a document.

Right now every document uses ReceiptExtractor. When you add new document types
later (for example invoices or notices), add a branch here.
"""

from __future__ import annotations

from src.extraction.receipt_rules import ReceiptExtractor

_DEFAULT_EXTRACTOR = ReceiptExtractor()


def get_extractor(doc_type: str = "receipt"):
    """Return the extractor for the requested document type."""
    if doc_type == "receipt":
        return _DEFAULT_EXTRACTOR
    raise ValueError(f"Unknown document type: {doc_type}")

