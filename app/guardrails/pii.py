"""PII handling.

The tension this module resolves: the appointment API REQUIRES patient_name,
so blanket redaction would destroy the one field booking depends on. Redacting
everything is not the safe answer -- it is the broken one.

So PII is tiered by purpose:

  NECESSARY   patient name -- kept in session state, used for booking, and
              scrubbed from anything leaving the process (traces, logs).
  UNNECESSARY email, phone, ID numbers, cards -- the assistant never needs
              these to triage or book, so they are replaced with placeholders
              before the text reaches the model or a trace.

Redaction happens at EGRESS (to the model, to traces, to logs), not at ingress,
because the application itself legitimately needs the name.

Regex rather than an NER model is a deliberate tradeoff: deterministic,
instant, trivially testable, and no extra container weight. See README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
# Loose on separators, strict on length, so it does not eat ordinary numbers.
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Requires at least 10 digits total, so an ISO date or a 3-digit number is
# never mistaken for a phone number. A redacted visit_date would break booking.
PHONE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?"
    r"(?:"
    r"\(\d{2,4}\)[\s.-]?(?:\d[\s.-]?){5,11}\d"   # (415) 555-2671
    r"|(?:\d[\s.-]?){9,14}\d"                        # 10-15 digits, any separators
    r")(?!\d)"
)
# Ends on a digit so a trailing separator is not swallowed into the placeholder.
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
AADHAAR = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
MRN = re.compile(r"\b(?:MRN|mrn)[:\s#]*([A-Za-z0-9-]{4,20})\b")

# Order matters. Longest-run patterns go first: a 16-digit card contains a
# 12-digit run, so AADHAAR would otherwise consume half a card number and leave
# the rest in clear text. CARD (13-19 digits) cannot match a 12-digit Aadhaar,
# so this order is safe in both directions.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", EMAIL),
    ("SSN", SSN),
    ("MRN", MRN),
    ("CARD", CARD),
    ("AADHAAR", AADHAAR),
    ("PHONE", PHONE),
]


@dataclass(slots=True)
class RedactionResult:
    text: str
    found: list[str] = field(default_factory=list)

    @property
    def had_pii(self) -> bool:
        return bool(self.found)


def redact(text: str) -> RedactionResult:
    """Replace unnecessary PII with typed placeholders.

    Placeholders are typed (not a blanket [REDACTED]) so the model still knows
    a phone number was mentioned and can respond sensibly without seeing it.
    """
    if not text:
        return RedactionResult(text=text)

    found: list[str] = []
    redacted = text
    for label, pattern in _RULES:
        redacted, hits = pattern.subn(f"[{label}_REDACTED]", redacted)
        if hits:
            found.extend([label] * hits)
    return RedactionResult(text=redacted, found=found)


def scrub_for_trace(text: str, patient_name: str | None = None) -> str:
    """Everything redact() does, plus the patient's name.

    The name is necessary INSIDE the process and must not leave it: traces and
    logs go to a third party, and a name plus a symptom is health data.
    """
    scrubbed = redact(text).text
    if patient_name and len(patient_name.strip()) >= 3:
        scrubbed = re.sub(
            re.escape(patient_name.strip()), "[PATIENT_NAME]", scrubbed, flags=re.IGNORECASE
        )
    return scrubbed
