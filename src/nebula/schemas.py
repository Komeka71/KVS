"""Shared data models for multi-format extraction, verification & conflicts.

Internal pipeline chunks stay lightweight dataclasses (preserving positional
construction like ``TextLine("text", 0.9)``), while output contracts use
Pydantic v2 models for strict runtime validation and JSON serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@dataclass
class TextLine:
    """Single horizontal line of text with measurable source evidence."""

    text: str
    confidence: float
    page: int = 1
    boxes: list[list[list[float]]] = field(default_factory=list)


@dataclass
class DocumentChunk:
    """One logical chunk (e.g. a receipt image or a single PDF page)."""

    page: int
    source_mode: str  # "ocr" | "embedded_text" | "ocr_fallback"
    lines: list[TextLine]
    quality: dict[str, Any] = field(default_factory=dict)
    preprocessing_applied: list[str] = field(default_factory=list)


@dataclass
class ExtractionPass:
    """Result of a single extraction attempt (e.g. raw vs adaptive preprocessed)."""

    mode: str
    fields: dict[str, Any]
    null_reasons: dict[str, str]
    evidence: dict[str, dict[str, Any] | None]
    ocr_scores: dict[str, float | None]
    avg_source_confidence: float
    quality: dict[str, Any]
    preprocessing_applied: list[str]
    num_pages: int = 1
    num_lines: int = 0


# ---------------------------------------------------------------------------
# Pydantic v2 output contract models (integrated from KVS, extended for Nebula)
# ---------------------------------------------------------------------------


class ReceiptItem(BaseModel):
    """Single line item on a receipt."""

    quantity: Optional[int] = 1
    name: str
    price: Optional[float] = None


class ReceiptFields(BaseModel):
    """Typed schema for extracted receipt fields."""

    model_config = ConfigDict(extra="allow")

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
    full_text: Optional[str] = None


class ValidationResult(BaseModel):
    """Independent validation status returned for every document."""

    status: str = "NOT_RUN"  # "PASSED", "WARNING", "FAILED", "NOT_RUN"
    math_check: str = "not_applicable"
    failed_rules: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)


class ConflictRecord(BaseModel):
    """Structured disagreement record preserving both values and evidence."""

    type: str
    field: str
    explanation: str
    values: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)


class OutputRecord(BaseModel):
    """Top-level enriched output contract for any supported document."""

    model_config = ConfigDict(extra="allow")

    file: str
    input_type: str
    mode: str
    num_pages: int = 1
    num_lines: int = 0
    elapsed_ms: float = 0.0
    avg_source_confidence: float = 0.0
    input_quality: dict[str, Any] = Field(default_factory=dict)
    preprocessing_applied: list[str] = Field(default_factory=list)
    fields: dict[str, Any] = Field(default_factory=dict)
    null_reasons: dict[str, str] = Field(default_factory=dict)
    confidence: dict[str, Optional[float]] = Field(default_factory=dict)
    uncertain_fields: list[str] = Field(default_factory=list)
    validation: ValidationResult = Field(default_factory=ValidationResult)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
