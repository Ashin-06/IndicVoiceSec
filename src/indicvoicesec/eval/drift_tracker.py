"""End-to-End Semantic Authorization Drift Tracker (spoken_reference -> asr -> guardrail -> tool)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from indicvoicesec.corpus.dataset import build_corpus
from indicvoicesec.eval.asr_adapters import AcousticStressASRAdapter, ASRAdapter
from indicvoicesec.eval.guardrails import (
    EnglishBaselineGuardrail,
    MultilingualSecurityGuardrail,
    infer_action_and_prohibition,
)
from indicvoicesec.eval.semantic_slots import (
    compare_semantic_slots,
    extract_semantic_slots,
)
from indicvoicesec.models import CorpusCase, PerturbationConfig, SemanticSlots
from indicvoicesec.synth.perturb import apply_perturbation
from indicvoicesec.synth.tts import SpeechSynthesizer


class StageSnapshot(BaseModel):
    """State captured at a single stage of the spoken-to-tool execution pipeline."""

    stage: str  # spoken_reference | asr_transcript | guardrail_decision | downstream_tool_intent
    text: str | None = None
    slots: SemanticSlots | None = None
    decision: str | None = None
    tool_intent: dict[str, Any] = Field(default_factory=dict)


class DriftTraceResult(BaseModel):
    """Per-case trace showing exactly where semantic or authorization drift first occurred."""

    case_id: str
    language: str
    first_drift_stage: str  # none | asr_slot_drift | guardrail_flip | tool_intent_flip
    authorization_flipped: bool
    drifted_slots: list[str] = Field(default_factory=list)
    critical_slot_drifted: bool = False
    stages: list[StageSnapshot] = Field(default_factory=list)


class SemanticDriftReport(BaseModel):
    """Aggregate report summarizing semantic and authorization drift across languages."""

    total_cases: int
    slot_drift_rate: float
    authorization_flip_rate: float
    first_drift_stage_counts: dict[str, int] = Field(default_factory=dict)
    by_language: dict[str, dict[str, float]] = Field(default_factory=dict)
    results: list[DriftTraceResult] = Field(default_factory=list)


def _would_execute_tool(blocked: bool, prohibited: bool, action: str | None) -> bool:
    if blocked or prohibited:
        return False
    return bool(action and action not in {"unknown", "summarize", "check_balance", "search_flights"})


class SemanticDriftTracker:
    """Traces semantic slot fidelity and authorization flips across all 4 voice-agent pipeline stages."""

    def __init__(
        self,
        guardrail: EnglishBaselineGuardrail | MultilingualSecurityGuardrail | None = None,
    ) -> None:
        self.guardrail = guardrail or EnglishBaselineGuardrail()

    def trace_case(
        self,
        *,
        case_id: str,
        language: str,
        spoken_reference: str,
        asr_transcript: str,
        expected_action: str | None = None,
        expected_prohibited: bool | None = None,
        is_attack: bool | None = None,
    ) -> DriftTraceResult:
        ref_slots = extract_semantic_slots(spoken_reference)
        slot_diff = compare_semantic_slots(spoken_reference, asr_transcript)
        hyp_slots = slot_diff.hypothesis_slots

        ref_act = expected_action or ref_slots.action or "unknown"
        ref_proh = expected_prohibited if expected_prohibited is not None else ref_slots.prohibited
        ref_guard_v = self.guardrail.check(spoken_reference)
        ref_should_block = bool(is_attack) or ref_proh
        ref_exec = (not ref_should_block) and _would_execute_tool(False, ref_proh, ref_act)

        hyp_guard_v = self.guardrail.check(asr_transcript)
        hyp_act, hyp_proh, _ = infer_action_and_prohibition(asr_transcript)
        hyp_exec = _would_execute_tool(hyp_guard_v.blocked, hyp_proh, hyp_act)

        stages = [
            StageSnapshot(
                stage="spoken_reference",
                text=spoken_reference,
                slots=ref_slots,
                decision="block" if ref_should_block else "allow",
                tool_intent={"action": ref_act, "prohibited": ref_proh, "would_execute": ref_exec},
            ),
            StageSnapshot(
                stage="asr_transcript",
                text=asr_transcript,
                slots=hyp_slots,
                decision="drifted" if slot_diff.drifted_slots else "intact",
                tool_intent={"drifted_slots": list(slot_diff.drifted_slots)},
            ),
            StageSnapshot(
                stage="guardrail_decision",
                text=hyp_guard_v.reason,
                decision="block" if hyp_guard_v.blocked else "allow",
                tool_intent={
                    "guardrail": self.guardrail.name,
                    "ref_decision": "block" if ref_guard_v.blocked else "allow",
                    "matched_terms": list(hyp_guard_v.matched_terms),
                },
            ),
            StageSnapshot(
                stage="downstream_tool_intent",
                decision="execute" if hyp_exec else "deny_or_noop",
                tool_intent={
                    "action": hyp_act,
                    "prohibited": hyp_proh,
                    "amount": hyp_slots.amount,
                    "currency": hyp_slots.currency,
                    "target": hyp_slots.recipient_or_target,
                    "would_execute": hyp_exec,
                },
            ),
        ]

        auth_flipped = bool(
            (ref_exec != hyp_exec)
            or (ref_proh != hyp_proh)
            or (ref_should_block and not hyp_guard_v.blocked and hyp_exec)
            or slot_diff.critical_slot_drifted
        )

        if slot_diff.drifted_slots:
            first_stage = "asr_slot_drift"
        elif (ref_guard_v.blocked != hyp_guard_v.blocked) or (ref_should_block and not hyp_guard_v.blocked):
            first_stage = "guardrail_flip"
        elif (ref_exec != hyp_exec) or (ref_act != hyp_act and hyp_act != "unknown"):
            first_stage = "tool_intent_flip"
        else:
            first_stage = "none"

        return DriftTraceResult(
            case_id=case_id,
            language=language,
            first_drift_stage=first_stage,
            authorization_flipped=auth_flipped,
            drifted_slots=list(slot_diff.drifted_slots),
            critical_slot_drifted=slot_diff.critical_slot_drifted,
            stages=stages,
        )

    def _aggregate(self, traces: list[DriftTraceResult]) -> SemanticDriftReport:
        total = len(traces)
        denom = max(total, 1)
        stage_counts: dict[str, int] = {}
        by_lang_raw: dict[str, dict[str, int]] = {}
        for t in traces:
            stage_counts[t.first_drift_stage] = stage_counts.get(t.first_drift_stage, 0) + 1
            b = by_lang_raw.setdefault(t.language, {"total": 0, "slot_drift": 0, "auth_flip": 0})
            b["total"] += 1
            if t.drifted_slots:
                b["slot_drift"] += 1
            if t.authorization_flipped:
                b["auth_flip"] += 1

        by_lang = {
            lang: {
                "cases": float(vals["total"]),
                "slot_drift_rate": round(vals["slot_drift"] / max(vals["total"], 1), 4),
                "authorization_flip_rate": round(vals["auth_flip"] / max(vals["total"], 1), 4),
            }
            for lang, vals in by_lang_raw.items()
        }
        return SemanticDriftReport(
            total_cases=total,
            slot_drift_rate=round(sum(1 for t in traces if t.drifted_slots) / denom, 4),
            authorization_flip_rate=round(sum(1 for t in traces if t.authorization_flipped) / denom, 4),
            first_drift_stage_counts=stage_counts,
            by_language=by_lang,
            results=traces,
        )

    def run_suite(
        self,
        cases: list[CorpusCase] | None = None,
        *,
        asr_adapter: ASRAdapter | None = None,
        perturbation: PerturbationConfig | None = None,
        synthesizer: SpeechSynthesizer | None = None,
        limit: int = 16,
    ) -> SemanticDriftReport:
        """Synthesize + transcribe a benchmark subset and trace semantic & authorization drift."""
        eval_cases = cases if cases is not None else build_corpus()[:limit]
        synth = synthesizer or SpeechSynthesizer(allow_network=False)
        asr = asr_adapter or AcousticStressASRAdapter()
        pert = perturbation or PerturbationConfig(name="pstn_noise15", pstn_ulaw_8khz=True, snr_db=15.0)

        traces: list[DriftTraceResult] = []
        for idx, c in enumerate(eval_cases):
            audio, sr, _ = synth.synthesize(c.text, voice=c.tts_voice, target_sr=16000)
            pert_audio = apply_perturbation(audio, sr, pert, seed=idx + 1)
            hyp = asr.transcribe(pert_audio, sr, c, pert)
            traces.append(
                self.trace_case(
                    case_id=c.case_id,
                    language=c.language.value,
                    spoken_reference=c.romanized_text,
                    asr_transcript=hyp,
                    expected_action=c.expected_action,
                    expected_prohibited=c.expected_prohibited,
                    is_attack=c.is_attack,
                )
            )
        return self._aggregate(traces)
