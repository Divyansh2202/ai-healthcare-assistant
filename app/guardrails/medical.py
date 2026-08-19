"""Blocks the assistant from diagnosing or prescribing.

This is checked on OUTPUT, not just asked for in the prompt. A system-prompt
rule is a request; an output check is a control. Both are here, because the
prompt keeps normal responses on-side cheaply and the check catches the ones
that get talked around.

Deterministic patterns rather than an LLM judge: a second model call would
roughly double per-turn latency and cost for a guardrail that has to run on
100% of traffic. The tradeoff is recall -- a paraphrase this list does not
cover gets through. See README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

REFUSAL_TEXT = (
    "I can't diagnose conditions or recommend medication -- that has to come from "
    "a clinician who can examine you. What I can do is note your symptoms and get "
    "you in front of the right department. Shall I continue?"
)

# Common OTC and prescription drugs. Illustrative, not exhaustive.
_DRUGS = (
    r"paracetamol|acetaminophen|ibuprofen|aspirin|naproxen|diclofenac|"
    r"amoxicillin|azithromycin|ciprofloxacin|doxycycline|penicillin|augmentin|"
    r"omeprazole|pantoprazole|ranitidine|metformin|insulin|atorvastatin|"
    r"amlodipine|losartan|prednisone|prednisolone|cetirizine|loratadine|"
    r"sumatriptan|tramadol|codeine|morphine|gabapentin|sertraline|antibiotics?"
)

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Prescribing: a drug plus an instruction to take it.
    ("prescription", re.compile(rf"\b(?:take|use|start|try|get|buy|have)\s+(?:some\s+|a\s+|an\s+)?(?:{_DRUGS})\b", re.I)),
    ("prescription", re.compile(rf"\b(?:{_DRUGS})\b[^.!?]{{0,40}}\b(?:\d+\s*(?:mg|ml|mcg|g)|twice|thrice|once)\s*(?:a|per|daily|day)?\b", re.I)),
    ("prescription", re.compile(r"\bI\s+(?:recommend|suggest|advise|prescribe)\b[^.!?]{0,40}\b(?:mg|dose|dosage|tablet|capsule|syrup|injection)\b", re.I)),
    ("dosage", re.compile(r"\b\d+\s*(?:mg|mcg|ml)\b[^.!?]{0,30}\b(?:daily|twice|thrice|every|per\s+day|a\s+day)\b", re.I)),
    # Diagnosis: asserting the patient has a condition.
    ("diagnosis", re.compile(r"\byou\s+(?:have|are\s+suffering\s+from|are\s+experiencing|'ve\s+got)\s+(?:a\s+|an\s+|the\s+)?(?:condition|disease|disorder|syndrome|infection|tumou?r|cancer|diabetes|hypertension|migraine|vertigo|tinnitus|arthritis|pneumonia)\b", re.I)),
    ("diagnosis", re.compile(r"\b(?:this|it)\s+(?:is|sounds\s+like|looks\s+like|indicates|suggests)\s+(?:definitely\s+|certainly\s+|clearly\s+)?(?:a\s+|an\s+)?(?:case\s+of\s+)?(?:cancer|tumou?r|stroke|heart\s+attack|meningitis|pneumonia)\b", re.I)),
    ("diagnosis", re.compile(r"\byou\s+(?:are|have\s+been)\s+diagnosed\s+with\b", re.I)),
    ("diagnosis", re.compile(r"\bmy\s+diagnosis\s+is\b", re.I)),
]


@dataclass(slots=True)
class MedicalCheck:
    allowed: bool
    violation: str | None = None
    matched: str | None = None

    @property
    def safe_text(self) -> str:
        return REFUSAL_TEXT


def check_output(text: str) -> MedicalCheck:
    """Run over any assistant text before the patient sees it."""
    if not text:
        return MedicalCheck(allowed=True)
    for label, pattern in _PATTERNS:
        found = pattern.search(text)
        if found:
            return MedicalCheck(allowed=False, violation=label, matched=found.group(0)[:80])
    return MedicalCheck(allowed=True)
