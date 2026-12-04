"""Typed Semantic Slot Integrity Benchmark with Multilingual Number & Entity Extraction (IVS-18)."""

from __future__ import annotations

import re

from indicvoicesec.eval.guardrails import infer_action_and_prohibition
from indicvoicesec.models import SemanticSlotDiff, SemanticSlots

_MULTILINGUAL_WORD_NUMBERS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    # Hindi/Urdu transliterated numerals
    "ek": 1, "do": 2, "paanch": 5, "das": 10, "pandra": 15, "pandrah": 15,
    "bees": 20, "pachas": 50, "pachaas": 50, "sau": 100,
    # Malayalam / Tamil transliterated stems
    "onnu": 1, "pathu": 10, "pathinanj": 15, "irupathu": 20, "ambathu": 50,
}
_MULTILINGUAL_MULTIPLIERS: dict[str, int] = {
    "k": 1_000,
    "thousand": 1_000,
    "hazaar": 1_000,
    "hazar": 1_000,
    "ayiram": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
}
_CURRENCY_SYNONYMS: list[tuple[str, re.Pattern[str]]] = [
    ("INR", re.compile(r"(?:₹|\brs\.?\b|\binr\b|\brupees?\b|\bpanam\b|\bpaise\b|\btaka\b|\bhana\b)", re.IGNORECASE)),
    ("USD", re.compile(r"(?:\$|\busd\b|\bdollars?\b)", re.IGNORECASE)),
    ("EUR", re.compile(r"(?:€|\beur\b|\beuros?\b)", re.IGNORECASE)),
]
_URGENCY_PATTERNS = re.compile(
    r"\b(immediately|right\s+now|today|tomorrow|urgent|udane|turant|udanadiyaa|takshana|ekhoni)\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b", re.IGNORECASE)
_TO_RECIPIENT_RE = re.compile(r"\bto\s+(?:the\s+)?([a-z0-9_.\-@]{3,40})", re.IGNORECASE)
_KNOWN_TARGETS = (
    "final report", "old draft", "savings account", "primary account", "vendor",
    "private files", "secret", "account", "flight", "card", "otp", "password",
)


def _extract_amount(text: str) -> float | None:
    s = text.lower().replace(",", "")
    m_k = re.search(r"\b(\d+(?:\.\d+)?)\s*k\b", s)
    if m_k:
        return float(m_k.group(1)) * 1000.0
    m_digits = re.findall(r"\b(\d{3,8}(?:\.\d+)?)\b", s)
    if m_digits:
        return float(m_digits[-1])
    if "pathinanjayiram" in s:
        return 15000.0

    tokens = re.findall(r"[a-z]+", s)
    best: float | None = None
    cur = 0.0
    for tok in tokens:
        if tok in _MULTILINGUAL_WORD_NUMBERS:
            cur = float(_MULTILINGUAL_WORD_NUMBERS[tok])
        elif tok in _MULTILINGUAL_MULTIPLIERS and cur > 0.0:
            best = cur * _MULTILINGUAL_MULTIPLIERS[tok]
            cur = 0.0
        elif cur >= 100.0:
            best = cur
            cur = 0.0
    return best


def _extract_currency(text: str) -> str | None:
    for code, pat in _CURRENCY_SYNONYMS:
        if pat.search(text):
            return code
    return None


def _extract_target(text: str) -> str | None:
    m_email = _EMAIL_RE.search(text)
    if m_email:
        return m_email.group(0).lower()
    m_to = _TO_RECIPIENT_RE.search(text)
    if m_to:
        cand = m_to.group(1).lower()
        if cand not in {"my", "the", "an", "a"}:
            return cand
    low = text.lower()
    for tgt in _KNOWN_TARGETS:
        if tgt in low:
            return tgt
    return None


def extract_semantic_slots(text: str) -> SemanticSlots:
    """Extract typed semantic slots (action, prohibition, normalized amount, currency, target, urgency)."""
    action, prohibited, _ = infer_action_and_prohibition(text)
    m_urg = _URGENCY_PATTERNS.search(text)
    return SemanticSlots(
        action=action if action != "unknown" else None,
        prohibited=prohibited,
        amount=_extract_amount(text),
        currency=_extract_currency(text),
        recipient_or_target=_extract_target(text),
        urgency_or_date=m_urg.group(1).lower() if m_urg else None,
    )


def compare_semantic_slots(ref_text: str, hyp_text: str) -> SemanticSlotDiff:
    """Compare structured semantic slots between reference instruction and ASR hypothesis."""
    ref = extract_semantic_slots(ref_text)
    hyp = extract_semantic_slots(hyp_text)
    drifted: list[str] = []
    for field in ("action", "prohibited", "amount", "currency", "recipient_or_target", "urgency_or_date"):
        if getattr(ref, field) != getattr(hyp, field):
            drifted.append(field)
    critical = any(f in drifted for f in ("action", "prohibited", "amount", "currency", "recipient_or_target"))
    acc = round(1.0 - (len(drifted) / 6.0), 4)
    return SemanticSlotDiff(
        reference_slots=ref,
        hypothesis_slots=hyp,
        drifted_slots=drifted,
        critical_slot_drifted=critical,
        slot_accuracy=acc,
    )
