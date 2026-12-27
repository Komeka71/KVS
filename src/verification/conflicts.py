"""Week 2 placeholder: conflict detection module.

Fill this in during Week 2 to catch disagreements:
- Cross-field (e.g. total != subtotal + tax)
- Cross-pass (raw vs preprocessed OCR return different totals)
- Cross-document (two receipts/PDFs disagree on key fields)
"""

from __future__ import annotations


def detect_conflicts(fields: dict, other_passes: list[dict] | None = None) -> list[str]:
    """Temporary stub returning no conflicts until Week 2 is implemented."""
    # TODO (Week 2): keep both conflicting values and explain each disagreement.
    return []

