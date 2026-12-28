"""Shared data models for multi-format extraction, verification & conflicts.

Internal pipeline chunks stay lightweight dataclasses (preserving positional
construction like ``TextLine("text", 0.9)``), while output contracts use
Pydantic v2 models for strict runtime validation and JSON serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
    document_type: str = "generic"


# ---------------------------------------------------------------------------
# Pydantic v2 output contract models
# ---------------------------------------------------------------------------


class ReceiptItem(BaseModel):
    """Single line item on a retail receipt."""

    quantity: Optional[int] = 1
    name: str
    price: Optional[float] = None


class ReceiptFields(BaseModel):
    """Typed schema for extracted retail receipt fields."""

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
    gratuity: Optional[float] = None
    total: Optional[float] = None
    items: list[ReceiptItem] = Field(default_factory=list)
    full_text: Optional[str] = None


class FeeItem(BaseModel):
    """Single fee head line item on an institutional fee receipt."""

    name: str
    amount: Optional[float] = None
    category: Optional[str] = None

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        return " ".join(str(v).split()).strip(" :;-|")

    @field_validator("amount")
    @classmethod
    def _round_amount(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return round(float(v), 2)


class FeeReceiptFields(BaseModel):
    """Typed Pydantic v2 schema for college/university fee receipts (PDF)."""

    model_config = ConfigDict(extra="allow")

    document_type: str = "fee_receipt"
    college_name: Optional[str] = None
    college_address: Optional[str] = None
    student_name: Optional[str] = None
    roll_number: Optional[str] = None
    application_no: Optional[str] = None
    receipt_no: Optional[str] = None
    date: Optional[str] = None
    academic_year: Optional[str] = None
    semester: Optional[str] = None
    course: Optional[str] = None
    department: Optional[str] = None
    division: Optional[str] = None
    fee_category: Optional[str] = None
    payment_mode: Optional[str] = None
    payment_status: Optional[str] = None
    transaction_id: Optional[str] = None
    bank_name: Optional[str] = None
    cheque_no: Optional[str] = None
    cheque_date: Optional[str] = None
    gst_no: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    currency: Optional[str] = None
    amount_in_words: Optional[str] = None
    fee_items: list[FeeItem] = Field(default_factory=list)
    fee_sum: Optional[float] = None
    transaction_charges: Optional[float] = None
    gross_amount: Optional[float] = None
    pending_amount: Optional[float] = None
    total_amount: Optional[float] = None
    full_text_preview: Optional[str] = None
    full_text: Optional[str] = None
    page_sources: dict[str, str] = Field(default_factory=dict)

    @field_validator("fee_sum", "transaction_charges", "gross_amount", "pending_amount", "total_amount")
    @classmethod
    def _round_money(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return round(float(v), 2)


class PDFNoticeFields(BaseModel):
    """Typed Pydantic v2 schema for college notices/circulars (PDF)."""

    model_config = ConfigDict(extra="allow")

    document_type: str = "notice"
    college_name: Optional[str] = None
    subject: Optional[str] = None
    date: Optional[str] = None
    content: Optional[str] = None
    reference_no: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    detected_amounts: list[float] = Field(default_factory=list)
    full_text_preview: Optional[str] = None
    full_text: Optional[str] = None
    page_sources: dict[str, str] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    """Explainable per-signal confidence breakdown for a single extracted field."""

    source_ocr: float = Field(ge=0.0, le=1.0)
    format_match: float = Field(ge=0.0, le=1.0)
    multi_pass_agreement: float = Field(ge=0.0, le=1.0)
    input_quality: float = Field(ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)
    is_uncertain: bool = False
    reason: str = ""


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
    document_type: Optional[str] = None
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
    confidence_breakdown: dict[str, ConfidenceBreakdown] = Field(default_factory=dict)
    uncertain_fields: list[str] = Field(default_factory=list)
    validation: ValidationResult = Field(default_factory=ValidationResult)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
