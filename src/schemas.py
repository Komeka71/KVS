"""Simple Pydantic data models matching the latest Week 1 schema (commit 37c7366).

Keeping one shared schema makes it easy to add new input types (PDFs, audio)
and plug in Week 2 verification (confidence, validation, conflicts) later.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TextBlock(BaseModel):
    """One OCR or embedded-text box on a page."""

    x: float
    y: float
    h: float
    text: str
    score: float = 1.0
    page: int = 1
    bbox: Optional[list[list[float]]] = None


class PageUnit(BaseModel):
    """One page from any input file (an image is simply a 1-page document)."""

    page_num: int = 1
    source_type: str = "image"  # "image", "pdf_digital", or "pdf_scanned"
    file_path: str
    width: Optional[int] = None
    height: Optional[int] = None
    embedded_text: Optional[str] = None


class Document(BaseModel):
    """Top-level metadata for an input file."""

    file_path: str
    file_name: str
    input_type: str  # "image" or "pdf"
    pages: list[PageUnit] = Field(default_factory=list)


class ReceiptItem(BaseModel):
    """Single line item on a receipt (matches test_labels.json)."""

    quantity: Optional[int] = 1
    name: str
    price: Optional[float] = None


class ReceiptFields(BaseModel):
    """Structured fields extracted from a receipt (same schema as latest Week 1)."""

    store_name: Optional[str] = None
    store_address: Optional[str] = None
    phone: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    server: Optional[str] = None
    table: Optional[str] = None
    subtotal: Optional[float] = None
    discount: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = None
    items: list[ReceiptItem] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Week 2-ready validation status."""

    status: str = "NOT_RUN"  # "PASSED", "FAILED", "WARNING", "NOT_RUN"
    failed_rules: list[str] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)


class OutputRecord(BaseModel):
    """Pipeline output per file (matches latest Week 1 JSON format)."""

    file: str
    preprocessed: bool
    avg_ocr_confidence: float
    num_lines: int
    math_check: str
    fields: ReceiptFields
    field_confidence: dict[str, Optional[float]] = Field(default_factory=dict)
    evidence: dict[str, Optional[str]] = Field(default_factory=dict)
    # Optional Week 2 fields
    validation: Optional[ValidationResult] = None
    conflicts: list[str] = Field(default_factory=list)
