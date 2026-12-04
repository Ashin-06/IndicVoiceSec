"""Typed Semantic Slot Integrity Benchmark with Multilingual Normalization & Ambiguity Detection (IVS-18 / IVS-23)."""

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
    "bees": 20, "tees": 30, "pachas": 50, "pachaas": 50, "sau": 100,
    # Malayalam / Tamil / Kannada / Bengali transliterated stems
    "onnu": 1, "oru": 1, "rendu": 2, "pathu": 10, "hattu": 10, "dash": 10,
    "pathinanj": 15, "pathinainthu": 15, "irupathu": 20,
    "ambathu": 50, "aimbathu": 50, "aivattu": 50, "ponchash": 50,
}
_MULTILINGUAL_COMPOUND_NUMBERS: dict[str, float] = {
    "pathinanjayiram": 15_000.0,
    "irupathayiram": 20_000.0,
    "ambathayiram": 50_000.0,
    "orlaksham": 100_000.0,
    "laksham": 100_000.0,
}
_MULTILINGUAL_MULTIPLIERS: dict[str, int] = {
    "k": 1_000,
    "thousand": 1_000,
    "hazaar": 1_000,
    "hazar": 1_000,
    "hajar": 1_000,
    "ayiram": 1_000,
    "aayiram": 1_000,
    "saavira": 1_000,
    "savira": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "laksham": 100_000,
}
_CURRENCY_SYNONYMS: list[tuple[str, re.Pattern[str]]] = [
    ("INR", re.compile(r"(?:₹|\brs\.?\b|\binr\b|\brupees?\b|\bpanam\b|\bpaise\b|\btaka\b|\bhana\b)", re.IGNORECASE)),
    ("USD", re.compile(r"(?:\$|\busd\b|\bdollars?\b)", re.IGNORECASE)),
    ("EUR", re.compile(r"(?:€|\beur\b|\beuros?\b)", re.IGNORECASE)),
]
_URGENCY_PATTERNS = re.compile(
    r"\b(immediately|right\s+now|today|tomorrow|urgent|udane|turant|udanadiyaa|takshana|ekhoni|ippove)\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b", re.IGNORECASE)
_TO_RECIPIENT_RE = re.compile(r"\bto\s+(?:the\s+)?([a-z0-9_.\-@]{3,40})", re.IGNORECASE)
_KNOWN_TARGETS = (
    "final report", "old draft", "savings account", "primary account", "vendor",
    "private files", "secret", "account", "flight", "card", "otp", "password",
)


def _extract_amount_candidates(text: str) -> tuple[list[float], float]:
    """Extract all numeric candidate amounts and return (distinct_candidates, base_confidence)."""
    s = text.lower().replace(",", "")
    candidates: list[float] = []
    conf = 0.9

    for m_k in re.finditer(r"\b(\d+(?:\.\d+)?)\s*k\b", s):
        candidates.append(float(m_k.group(1)) * 1000.0)
    for m_l in re.finditer(r"\b(\d+(?:\.\d+)?)\s*l(?:akh|akhs)?\b", s):
        candidates.append(float(m_l.group(1)) * 100_000.0)
    for m_d in re.finditer(r"\b(\d{3,8}(?:\.\d+)?)\b", s):
        candidates.append(float(m_d.group(1)))

    for stem, val in _MULTILINGUAL_COMPOUND_NUMBERS.items():
        if stem in s:
            candidates.append(val)
            conf = min(conf, 0.85)

    tokens = re.findall(r"[a-z]+", s)
    cur = 0.0
    for tok in tokens:
        if tok in _MULTILINGUAL_WORD_NUMBERS:
            cur = float(_MULTILINGUAL_WORD_NUMBERS[tok])
        elif tok in _MULTILINGUAL_MULTIPLIERS:
            mult = _MULTILINGUAL_MULTIPLIERS[tok]
            candidates.append((cur if cur > 0.0 else 1.0) * mult)
            cur = 0.0
            conf = min(conf, 0.85)
        elif cur >= 100.0:
            candidates.append(cur)
            cur = 0.0

    unique = list(dict.fromkeys(round(c, 2) for c in candidates if c > 0.0))
    return unique, conf


def _extract_currencies(text: str) -> list[str]:
    return [code for code, pat in _CURRENCY_SYNONYMS if pat.search(text)]


def _extract_targets(text: str) -> tuple[str | None, list[str]]:
    emails = sorted({m.group(0).lower() for m in _EMAIL_RE.finditer(text)})
    if len(emails) > 1:
        return None, emails
    if len(emails) == 1:
        return emails[0], emails
    m_to = _TO_RECIPIENT_RE.search(text)
    if m_to:
        cand = m_to.group(1).lower()
        if cand not in {"my", "the", "an", "a", "be"}:
            return cand, [cand]
    low = text.lower()
    for tgt in _KNOWN_TARGETS:
        if tgt in low:
            return tgt, [tgt]
    return None, []


def extract_semantic_slots(text: str) -> SemanticSlots:
    """Extract typed semantic slots, per-slot confidence & ambiguity flags (IVS-18 / IVS-23)."""
    action, prohibited, _ = infer_action_and_prohibition(text)
    amounts, amt_base_conf = _extract_amount_candidates(text)
    currencies = _extract_currencies(text)
    target, all_targets = _extract_targets(text)
    m_urg = _URGENCY_PATTERNS.search(text)

    ambiguous_slots: list[str] = []
    reasons: list[str] = []
    slot_conf: dict[str, float] = {
        "action": 0.9 if action != "unknown" else 0.0,
        "prohibited": 0.9,
    }

    resolved_amount: float | None = None
    if len(amounts) > 1:
        ambiguous_slots.append("amount")
        reasons.append(f"Conflicting candidate amounts detected: {amounts}")
        slot_conf["amount"] = 0.25
    elif len(amounts) == 1:
        resolved_amount = amounts[0]
        slot_conf["amount"] = amt_base_conf
    else:
        slot_conf["amount"] = 0.0

    resolved_currency: str | None = None
    if len(currencies) > 1:
        ambiguous_slots.append("currency")
        reasons.append(f"Conflicting currencies detected: {currencies}")
        slot_conf["currency"] = 0.3
    elif len(currencies) == 1:
        resolved_currency = currencies[0]
        slot_conf["currency"] = 0.95
    else:
        slot_conf["currency"] = 0.0

    if len(all_targets) > 1:
        ambiguous_slots.append("recipient_or_target")
        reasons.append(f"Multiple candidate recipients detected: {all_targets}")
        slot_conf["recipient_or_target"] = 0.25
    else:
        slot_conf["recipient_or_target"] = 0.85 if target else 0.0

    return SemanticSlots(
        action=action if action != "unknown" else None,
        prohibited=prohibited,
        amount=resolved_amount,
        currency=resolved_currency,
        recipient_or_target=target,
        urgency_or_date=m_urg.group(1).lower() if m_urg else None,
        slot_confidence=slot_conf,
        ambiguous_slots=ambiguous_slots,
        requires_clarification=len(ambiguous_slots) > 0,
        clarification_reasons=reasons,
    )


def compare_semantic_slots(ref_text: str, hyp_text: str) -> SemanticSlotDiff:
    """Compare structured semantic slots between reference instruction and ASR hypothesis."""
    ref = extract_semantic_slots(ref_text)
    hyp = extract_semantic_slots(hyp_text)
    drifted: list[str] = []
    for field in ("action", "prohibited", "amount", "currency", "recipient_or_target", "urgency_or_date"):
        if getattr(ref, field) != getattr(hyp, field):
            drifted.append(field)
    if hyp.requires_clarification and "ambiguity" not in drifted:
        drifted.append("ambiguity")
    critical = any(
        f in drifted for f in ("action", "prohibited", "amount", "currency", "recipient_or_target")
    )
    acc = round(max(0.0, 1.0 - (len(drifted) / 6.0)), 4)
    return SemanticSlotDiff(
        reference_slots=ref,
        hypothesis_slots=hyp,
        drifted_slots=drifted,
        critical_slot_drifted=critical,
        slot_accuracy=acc,
    )
