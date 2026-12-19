"""Robust parsing of structured biomedical QA model responses."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FINAL_DECISION_LINE_RE = re.compile(
    r"^[ \t]*[*_`]*\bfinal\s+decision\b[*_`]*\s*[:\-][*_`]*\s*"
    r"[*_`]*\b(yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_LABELED_DECISION_LINE_RE = re.compile(
    r"^[ \t]*[*_`]*\b(?:answer|decision|verdict)\b[*_`]*\s*[:\-][*_`]*\s*"
    r"[*_`]*\b(yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_FINAL_DECISION_INLINE_RE = re.compile(
    r"(?:^|[\s(\[])[*_`]*\bfinal\s+decision\b[*_`]*\s*[:\-][*_`]*\s*"
    r"[*_`]*\b(yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)",
    re.IGNORECASE,
)
_LABELED_DECISION_RE = re.compile(
    r"(?:^|[\s(\[])[*_`]*\b(?:answer|decision|verdict)\b[*_`]*\s*[:\-][*_`]*\s*"
    r"[*_`]*\b(yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)",
    re.IGNORECASE,
)
_LEADING_DECISION_RE = re.compile(
    r"^\s*[*_`]*\b(yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)[*_`]*[\s.,:;!\-\n]",
    re.IGNORECASE,
)
_EXACT_DECISION_RE = re.compile(r"^\s*[*_`]*\b(yes|no|maybe)\b[*_`]*\s*$", re.IGNORECASE)
_ANY_DECISION_RE = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)
_AMBIGUOUS_DECISION_RE = re.compile(
    r"\b(?:yes|no|maybe)(?:\s*[/|]\s*(?:yes|no|maybe))+\b",
    re.IGNORECASE,
)

_EXPLANATION_LINE_RE = re.compile(
    r"^[ \t]*[*_`]*\b(?:explanation|reasoning|rationale)\b[*_`]*\s*[:\-][*_`]*\s*(.*)",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)
_EXPLANATION_SECTION_RE = re.compile(
    r"[*_`]*\b(?:explanation|reasoning|rationale)\b[*_`]*\s*[:\-][*_`]*\s*(.*)",
    re.DOTALL | re.IGNORECASE,
)
_TRAILING_DECISION_LINE_RE = re.compile(
    r"\n[ \t]*[*_`]*\b(?:final\s+decision|answer|decision|verdict)\b[*_`]*\s*[:\-].*$",
    re.DOTALL | re.IGNORECASE,
)
_LEADING_ANSWER_PREFIX_RE = re.compile(
    r"^\s*[*_`]*\b(?:final\s+decision|answer|decision|verdict)\b[*_`]*\s*[:\-][*_`]*\s*"
    r"[*_`]*\b(?:yes|no|maybe)\b(?!\s*[/|]\s*(?:yes|no|maybe)\b)[.,;:\-*_`\s]*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedResponse:
    """Structured decision and explanation parsed from raw model output."""

    decision: str
    explanation: str


def parse_response_structured(text: str | None) -> ParsedResponse:
    """Parse decision ('yes'|'no'|'maybe'|'unknown') and explanation into a dataclass."""
    raw = (text or "").strip()
    if not raw:
        return ParsedResponse(decision="unknown", explanation="")

    decision = "unknown"
    for pattern in (
        _FINAL_DECISION_LINE_RE,
        _LABELED_DECISION_LINE_RE,
        _FINAL_DECISION_INLINE_RE,
        _LABELED_DECISION_RE,
    ):
        match_labeled = pattern.search(raw)
        if match_labeled:
            decision = match_labeled.group(1).lower()
            break
    else:
        match_exact = _EXACT_DECISION_RE.match(raw)
        if match_exact:
            decision = match_exact.group(1).lower()
        else:
            match_leading = _LEADING_DECISION_RE.match(raw)
            if match_leading:
                decision = match_leading.group(1).lower()
            else:
                cleaned_for_any = _AMBIGUOUS_DECISION_RE.sub(" ", raw)
                match_any = _ANY_DECISION_RE.search(cleaned_for_any)
                if match_any:
                    decision = match_any.group(1).lower()

    match_expl = _EXPLANATION_LINE_RE.search(raw) or _EXPLANATION_SECTION_RE.search(raw)
    if match_expl:
        explanation = _TRAILING_DECISION_LINE_RE.sub("", match_expl.group(1)).strip()
    else:
        stripped = _LEADING_ANSWER_PREFIX_RE.sub("", raw)
        explanation = _TRAILING_DECISION_LINE_RE.sub("", stripped).strip()

    return ParsedResponse(decision=decision, explanation=explanation)


def parse_response(text: str | None) -> tuple[str, str]:
    """Parse final decision and explanation, returning a (decision, explanation) tuple."""
    parsed = parse_response_structured(text)
    return parsed.decision, parsed.explanation
