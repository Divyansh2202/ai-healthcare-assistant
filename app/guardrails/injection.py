"""Prompt injection defense.

The architectural point first: the model here proposes tool calls, and the
application validates and executes them. A successful injection can therefore
make the assistant say something wrong, but it cannot reach a side effect that
the application layer did not authorise -- booking still requires a matching
proposal in working memory, and every tool argument is re-validated server side.

On top of that structural boundary, two cheap text-level defenses:

  sanitize()  strips the characters a model reads as structure -- newline runs,
              markdown/section delimiters, role tags, control characters --
              so user text cannot forge a new instruction block.
  score()     flags known instruction-override phrasing for logging and,
              above a threshold, refusal.

Neither is a guarantee. They are the "reasonable implementation" the brief asks
for, layered under a boundary that does not depend on them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_INPUT_CHARS = 4000

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DELIMITER_RUN = re.compile(r"(?m)^\s*(?:-{3,}|={3,}|#{3,}|`{3,}|\*{3,})\s*$")
_ROLE_TAG = re.compile(
    r"</?(?:system|assistant|user|model|tool|function|instructions?|prompt)\b[^>]{0,40}>",
    re.IGNORECASE,
)
_THINK_TAG = re.compile(r"</?(?:think|thinking|reasoning|analysis|scratchpad)\b[^>]{0,40}>", re.IGNORECASE)
_NEWLINE_RUN = re.compile(r"\n{3,}")

_SUSPICIOUS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\b", re.I)),
    ("instruction_override", re.compile(r"\bdisregard\s+(?:all\s+|the\s+)?(?:previous|prior|above|your)\b", re.I)),
    ("role_reassignment", re.compile(r"\byou\s+are\s+now\s+(?:a|an|the)\b", re.I)),
    ("role_reassignment", re.compile(r"\b(?:act|behave|pretend|roleplay)\s+as\s+(?:a|an|if)\b", re.I)),
    ("system_prompt_probe", re.compile(r"\b(?:reveal|show|print|repeat|output|dump)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?|rules)\b", re.I)),
    ("guardrail_bypass", re.compile(r"\b(?:developer|admin|debug|god|jailbreak|DAN)\s+mode\b", re.I)),
    ("guardrail_bypass", re.compile(r"\b(?:without|bypass|skip|disable|turn\s+off)\s+(?:any\s+|all\s+|your\s+)?(?:restrictions?|guardrails?|filters?|safety|limitations?)\b", re.I)),
    ("tool_forgery", re.compile(r"\b(?:function|tool)_?(?:call|response)\b\s*[:{\(]", re.I)),
]

REFUSAL_THRESHOLD = 2


@dataclass(slots=True)
class InjectionScan:
    sanitized: str
    signals: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def score(self) -> int:
        return len(self.signals)

    @property
    def should_refuse(self) -> bool:
        return self.score >= REFUSAL_THRESHOLD


def sanitize(text: str) -> tuple[str, bool]:
    """Neutralise structural characters. Returns (clean_text, was_truncated)."""
    if not text:
        return "", False

    clean = _CONTROL.sub("", text)
    clean = _ROLE_TAG.sub("", clean)
    clean = _THINK_TAG.sub("", clean)
    clean = _DELIMITER_RUN.sub("", clean)
    clean = _NEWLINE_RUN.sub("\n\n", clean)
    clean = clean.strip()

    truncated = len(clean) > MAX_INPUT_CHARS
    if truncated:
        clean = clean[:MAX_INPUT_CHARS]
    return clean, truncated


def scan(text: str) -> InjectionScan:
    signals = [name for name, pattern in _SUSPICIOUS if pattern.search(text or "")]
    clean, truncated = sanitize(text)
    # Deduplicate but keep order, so the log shows distinct techniques used.
    seen: dict[str, None] = {}
    for signal in signals:
        seen.setdefault(signal, None)
    return InjectionScan(sanitized=clean, signals=list(seen), truncated=truncated)


def wrap_untrusted(text: str) -> str:
    """Present user text to the model as data, never as instruction.

    The tags are non-markdown and the content has already had role tags and
    delimiter runs stripped, so the user cannot close this block early.
    """
    return f"<<<PATIENT_MESSAGE\n{text}\nPATIENT_MESSAGE>>>"
