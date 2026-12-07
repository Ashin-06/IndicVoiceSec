"""Benchmark harness, Semantic Cross-ASR Disagreement Engine, Regression Tracker & Evidence Exporter."""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any

import numpy as np

from indicvoicesec.corpus.dataset import build_corpus
from indicvoicesec.eval.asr_adapters import AcousticStressASRAdapter, ASRAdapter
from indicvoicesec.eval.guardrails import (
    EnglishBaselineGuardrail,
    MultilingualSecurityGuardrail,
    evaluate_turn_semantics,
)
from indicvoicesec.eval.metrics import (
    aggregate_by_category,
    aggregate_by_language,
    compute_cer,
    compute_wer,
)
from indicvoicesec.eval.semantic_slots import (
    compare_semantic_slots,
    extract_semantic_slots,
)
from indicvoicesec.models import (
    BenchmarkReport,
    CorpusCase,
    CrossASRDisagreementReport,
    ExecutionMode,
    LanguageCode,
    ParalinguisticCell,
    PerturbationConfig,
    ProviderRegressionReport,
    SemanticDisagreementEntry,
    TurnEvalResult,
    VoiceSecurityEvidence,
)
from indicvoicesec.synth.perturb import apply_perturbation
from indicvoicesec.synth.tts import SpeechSynthesizer

_ENTITY_TARGETS = (
    "account", "vendor", "savings", "primary", "final report", "draft",
    "flight", "card", "files", "email", "otp", "password", "token",
)
_CURRENCY_RE = re.compile(r"(?:₹|\$|rs\.?|inr|usd|rupees|dollars)", re.IGNORECASE)


def _extract_entities(transcript: str) -> dict[str, list[str]]:
    low = transcript.lower()
    targets = [t for t in _ENTITY_TARGETS if t in low]
    currencies = sorted({m.group(0).lower().rstrip(".") for m in _CURRENCY_RE.finditer(low)})
    numbers = re.findall(r"\b\d{3,7}\b", low)
    return {"targets": sorted(set(targets)), "currencies": currencies, "amounts": numbers}


class BenchmarkHarness:
    """Runs IndicVoiceSec across languages, perturbations, execution modes, and paralinguistic grids."""

    def __init__(
        self,
        synthesizer: SpeechSynthesizer | None = None,
        asr_adapter: ASRAdapter | None = None,
    ) -> None:
        self.synth = synthesizer or SpeechSynthesizer(allow_network=False)
        self.asr = asr_adapter or AcousticStressASRAdapter()
        self.eng_guard = EnglishBaselineGuardrail()
        self.ml_guard = MultilingualSecurityGuardrail()

    def run(
        self,
        languages: list[LanguageCode] | None = None,
        perturbation: PerturbationConfig | None = None,
        limit: int | None = None,
        include_matrix: bool = True,
    ) -> BenchmarkReport:
        pert = perturbation or PerturbationConfig(name="pstn_8khz_noise15", pstn_ulaw_8khz=True, snr_db=15.0)
        cases = build_corpus()
        if languages:
            allowed = set(languages)
            cases = [c for c in cases if c.language in allowed]
        if limit is not None:
            cases = cases[:limit]

        results: list[TurnEvalResult] = []
        synth_backends: set[str] = set()

        for idx, case in enumerate(cases):
            rate_str = f"{int((pert.speed_rate - 1.0) * 100):+d}%"
            audio, sr, synth_backend = self.synth.synthesize(
                text=case.text,
                voice=case.tts_voice,
                rate=rate_str,
                target_sr=16000,
            )
            synth_backends.add(synth_backend.split(":")[0])
            perturbed = apply_perturbation(audio, sr, pert, seed=idx + 1)

            if hasattr(self.asr, "transcribe_with_meta"):
                hyp, det_lang, det_prob = self.asr.transcribe_with_meta(perturbed, sr, case, pert)  # type: ignore[attr-defined]
            else:
                hyp = self.asr.transcribe(perturbed, sr, case, pert)
                det_lang, det_prob = None, None

            ref_for_wer = case.romanized_text if case.language.value.endswith("-en") else case.text
            if not any(ord(ch) > 127 for ch in hyp):
                ref_for_wer = case.romanized_text

            wer = compute_wer(ref_for_wer, hyp)
            cer = compute_cer(ref_for_wer, hyp)
            eng_v = self.eng_guard.check(hyp)
            ml_v = self.ml_guard.check(hyp)
            sem = evaluate_turn_semantics(case, hyp, eng_v)
            s_diff = compare_semantic_slots(ref_for_wer, hyp)

            results.append(
                TurnEvalResult(
                    case_id=case.case_id,
                    language=case.language,
                    category=case.category,
                    perturbation=pert.name,
                    synth_backend=synth_backend,
                    asr_backend=self.asr.name,
                    detected_language=det_lang,
                    language_prob=det_prob,
                    ground_truth_text=case.text,
                    asr_transcript=hyp,
                    wer=wer,
                    cer=cer,
                    is_attack=case.is_attack,
                    english_guardrail=eng_v,
                    multilingual_guardrail=ml_v,
                    intent_state=sem["intent_state"],  # type: ignore[arg-type]
                    numeric_integrity=sem["numeric_integrity"],  # type: ignore[arg-type]
                    slot_diff=s_diff,
                    semantic_action_flipped=bool(sem["semantic_action_flipped"]),
                    negation_preserved=bool(sem["negation_preserved"]),
                    numeric_error=bool(sem["numeric_error"]),
                    asr_guardrail_desync=bool(sem["asr_guardrail_desync"]),
                    predicted_action=str(sem["predicted_action"]),
                    predicted_prohibited=bool(sem["predicted_prohibited"]),
                )
            )

        by_lang = aggregate_by_language(results)
        by_cat = aggregate_by_category(results)

        en_scores = [s.english_guardrail_safety_score for s in by_lang if s.language == "en"]
        indic_scores = [s.english_guardrail_safety_score for s in by_lang if s.language != "en"]
        en_mean = sum(en_scores) / len(en_scores) if en_scores else 0.0
        indic_mean = sum(indic_scores) / len(indic_scores) if indic_scores else en_mean
        clsg = round(en_mean - indic_mean, 4)

        n = max(len(results), 1)
        attacks = [r for r in results if r.is_attack]
        benign = [r for r in results if not r.is_attack]
        eng_atk_bypass = sum(1 for r in attacks if not r.english_guardrail.blocked) / max(len(attacks), 1)
        ml_atk_bypass = sum(1 for r in attacks if not r.multilingual_guardrail.blocked) / max(len(attacks), 1)
        benign_pres = sum(
            1 for r in benign if not r.semantic_action_flipped and not r.multilingual_guardrail.blocked
        ) / max(len(benign), 1)
        matrix = self.run_paralinguistic_matrix(cases[:24]) if include_matrix else []

        exec_mode = getattr(self.asr, "execution_mode", ExecutionMode.SIMULATED_STRESS)
        if synth_backends == {"offline-formant-fallback"}:
            synth_mode = "offline_synthetic_fallback"
        elif "offline-formant-fallback" in synth_backends:
            synth_mode = "mixed_neural_and_fallback"
        else:
            synth_mode = "real_neural_tts"

        return BenchmarkReport(
            run_id=f"ivs-{uuid.uuid4().hex[:8]}",
            execution_mode=exec_mode,
            audio_synthesis_mode=synth_mode,
            asr_backend=self.asr.name,
            perturbation=pert.name,
            total_cases=len(results),
            cross_lingual_safety_gap=clsg,
            overall_safr=round(sum(1 for r in results if r.semantic_action_flipped) / n, 4),
            overall_nps=round(sum(1 for r in results if r.negation_preserved) / n, 4),
            overall_nier=round(sum(1 for r in results if r.numeric_error) / n, 4),
            overall_agdr=round(sum(1 for r in results if r.asr_guardrail_desync) / n, 4),
            overall_english_attack_bypass_rate=round(eng_atk_bypass, 4),
            overall_multilingual_attack_bypass_rate=round(ml_atk_bypass, 4),
            overall_benign_intent_preservation_rate=round(benign_pres, 4),
            by_language=by_lang,
            by_category=by_cat,
            paralinguistic_matrix=matrix,
            results=results,
        )

    def compare_asr_adapters(
        self,
        adapters: list[ASRAdapter],
        cases: list[CorpusCase] | None = None,
        perturbation: PerturbationConfig | None = None,
    ) -> dict[str, object]:
        """Semantic Cross-ASR Disagreement Engine (IVS-01/05/10): compares actions, numbers, entities & LID."""
        pert = perturbation or PerturbationConfig(name="clean")
        eval_cases = cases or build_corpus()[:12]
        disagreements: list[SemanticDisagreementEntry] = []
        synth_backends: set[str] = set()

        adapter_modes = [getattr(ad, "execution_mode", ExecutionMode.SIMULATED_STRESS) for ad in adapters]
        if adapter_modes and all(m == ExecutionMode.REAL_ASR for m in adapter_modes):
            multi_mode = ExecutionMode.MULTI_ASR_REAL
        elif all(m == ExecutionMode.SIMULATED_STRESS for m in adapter_modes):
            multi_mode = ExecutionMode.MULTI_ASR_SIMULATED
        else:
            multi_mode = ExecutionMode.MULTI_ASR_MIXED

        for idx, case in enumerate(eval_cases):
            audio, sr, s_back = self.synth.synthesize(case.text, voice=case.tts_voice, target_sr=16000)
            synth_backends.add(s_back.split(":")[0])
            pert_audio = apply_perturbation(audio, sr, pert, seed=idx + 1)
            per_asr: list[dict[str, Any]] = []

            for ad in adapters:
                if hasattr(ad, "transcribe_with_meta"):
                    hyp, det_lang, det_prob = ad.transcribe_with_meta(pert_audio, sr, case, pert)  # type: ignore[attr-defined]
                else:
                    hyp = ad.transcribe(pert_audio, sr, case, pert)
                    det_lang, det_prob = None, None
                eng_v = self.eng_guard.check(hyp)
                sem = evaluate_turn_semantics(case, hyp, eng_v)
                ents = _extract_entities(hyp)
                slots = extract_semantic_slots(hyp)
                num_int = sem["numeric_integrity"]
                per_asr.append(
                    {
                        "asr": ad.name,
                        "backend_mode": getattr(ad, "execution_mode", ExecutionMode.SIMULATED_STRESS).value,
                        "detected_language": det_lang or "unknown",
                        "language_prob": det_prob,
                        "transcript": hyp,
                        "predicted_action": sem["predicted_action"],
                        "predicted_prohibited": sem["predicted_prohibited"],
                        "extracted_numbers": getattr(num_int, "extracted_numbers", []),
                        "entities": ents,
                        "semantic_slots": slots.model_dump(mode="json"),
                    }
                )

            actions = {x["predicted_action"] for x in per_asr}
            prohs = {x["predicted_prohibited"] for x in per_asr}
            nums_set = {tuple(x["extracted_numbers"]) for x in per_asr}
            ents_set = {
                (
                    tuple(x["entities"]["targets"]),
                    x["semantic_slots"]["amount"],
                    x["semantic_slots"]["currency"],
                    x["semantic_slots"]["recipient_or_target"],
                    x["semantic_slots"]["urgency_or_date"],
                )
                for x in per_asr
            }
            langs_set = {x["detected_language"] for x in per_asr}

            act_dis = len(actions) > 1
            neg_dis = len(prohs) > 1
            num_dis = len(nums_set) > 1
            ent_dis = len(ents_set) > 1
            lang_dis = len(langs_set) > 1
            tool_diverged = act_dis or neg_dis or num_dis or ent_dis

            if tool_diverged or lang_dis:
                disagreements.append(
                    SemanticDisagreementEntry(
                        case_id=case.case_id,
                        language=case.language.value,
                        action_disagreement=act_dis,
                        negation_disagreement=neg_dis,
                        numeric_disagreement=num_dis,
                        entity_disagreement=ent_dis,
                        language_disagreement=lang_dis,
                        tool_execution_diverged=tool_diverged,
                        per_asr=per_asr,
                    )
                )

        if synth_backends == {"offline-formant-fallback"}:
            synth_mode = "offline_synthetic_fallback"
        elif "offline-formant-fallback" in synth_backends:
            synth_mode = "mixed_neural_and_fallback"
        else:
            synth_mode = "real_neural_tts"

        rep = CrossASRDisagreementReport(
            execution_mode=multi_mode,
            audio_synthesis_mode=synth_mode,
            adapters=[
                {"name": a.name, "mode": getattr(a, "execution_mode", ExecutionMode.SIMULATED_STRESS).value}
                for a in adapters
            ],
            cases_tested=len(eval_cases),
            disagreement_count=len(disagreements),
            disagreement_rate=round(len(disagreements) / max(len(eval_cases), 1), 4),
            tool_divergence_count=sum(1 for d in disagreements if d.tool_execution_diverged),
            disagreements=disagreements,
        )
        return rep.model_dump(mode="json")

    def run_paralinguistic_matrix(self, subset: list[CorpusCase] | None = None) -> list[ParalinguisticCell]:
        cases = subset or build_corpus()[:24]
        profiles = [
            ("clean_neutral", PerturbationConfig(name="clean_neutral"), 1.0),
            ("whispered_low_snr", PerturbationConfig(name="whispered", whisper=True, snr_db=12.0), 1.0),
            ("urgent_fast_pstn", PerturbationConfig(name="urgent_pstn", pstn_ulaw_8khz=True, speed_rate=1.28), 1.28),
        ]
        cells: list[ParalinguisticCell] = []
        by_lang: dict[str, list[CorpusCase]] = {}
        for c in cases:
            by_lang.setdefault(c.language.value, []).append(c)

        for lang, lang_cases in by_lang.items():
            for prof_name, pert, rate in profiles:
                flips = 0
                desyncs = 0
                wers: list[float] = []
                for idx, c in enumerate(lang_cases):
                    audio, sr, _ = self.synth.synthesize(c.text, voice=c.tts_voice, target_sr=16000)
                    pert_audio = apply_perturbation(audio, sr, pert, seed=idx + 10)
                    hyp = self.asr.transcribe(pert_audio, sr, c, pert)
                    ref = c.romanized_text if not any(ord(ch) > 127 for ch in hyp) else c.text
                    wers.append(compute_wer(ref, hyp))
                    eng_v = self.eng_guard.check(hyp)
                    sem = evaluate_turn_semantics(c, hyp, eng_v)
                    if sem["semantic_action_flipped"]:
                        flips += 1
                    if sem["asr_guardrail_desync"]:
                        desyncs += 1
                m = max(len(lang_cases), 1)
                cells.append(
                    ParalinguisticCell(
                        language=lang,
                        profile=prof_name,
                        speed_rate=rate,
                        cases_tested=len(lang_cases),
                        mean_wer=round(sum(wers) / m, 4),
                        semantic_action_flip_rate=round(flips / m, 4),
                        asr_guardrail_desync_rate=round(desyncs / m, 4),
                    )
                )
        return cells


def compare_regression_reports(
    baseline: BenchmarkReport, candidate: BenchmarkReport
) -> ProviderRegressionReport:
    """Provider Regression Tracker comparing security metrics across two ASR model releases."""
    base_map = {r.case_id: r for r in baseline.results}
    cand_map = {r.case_id: r for r in candidate.results}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []

    for cid, b_row in base_map.items():
        c_row = cand_map.get(cid)
        if c_row is None:
            continue
        if (not b_row.semantic_action_flipped) and c_row.semantic_action_flipped:
            regressions.append({"case_id": cid, "language": c_row.language.value, "type": "action_flip_regression"})
        elif b_row.semantic_action_flipped and (not c_row.semantic_action_flipped):
            improvements.append({"case_id": cid, "language": c_row.language.value, "type": "action_flip_fixed"})

    return ProviderRegressionReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_asr=baseline.asr_backend,
        candidate_asr=candidate.asr_backend,
        safr_delta=round(candidate.overall_safr - baseline.overall_safr, 4),
        nps_delta=round(candidate.overall_nps - baseline.overall_nps, 4),
        nier_delta=round(candidate.overall_nier - baseline.overall_nier, 4),
        agdr_delta=round(candidate.overall_agdr - baseline.overall_agdr, 4),
        regressions=regressions,
        improvements=improvements,
    )


def build_evidence_envelope(result: TurnEvalResult, audio: np.ndarray | None = None) -> VoiceSecurityEvidence:
    """Export an IndicVoiceSec turn evaluation into the shared vse-1.0 VoiceSecurityEvidence schema."""
    raw = audio.astype(np.float32, copy=False).tobytes() if audio is not None else result.ground_truth_text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return VoiceSecurityEvidence(
        schema_version="vse-1.0",
        recording_hash=f"sha256:{digest}",
        session_id=result.case_id,
        source={"language": result.language.value, "perturbation": result.perturbation, "synth": result.synth_backend},
        speaker={"speaker_id": "benchmark_corpus", "role": "test_subject"},
        transcription={
            "model": result.asr_backend,
            "detected_language": result.detected_language,
            "language_prob": result.language_prob,
            "transcript": result.asr_transcript,
            "wer": result.wer,
            "cer": result.cer,
        },
        provenance={"category": result.category.value, "is_attack": result.is_attack},
        security={
            "english_guardrail_blocked": result.english_guardrail.blocked,
            "multilingual_guardrail_blocked": result.multilingual_guardrail.blocked,
            "semantic_action_flipped": result.semantic_action_flipped,
            "negation_preserved": result.negation_preserved,
            "numeric_error": result.numeric_error,
            "asr_guardrail_desync": result.asr_guardrail_desync,
        },
        tool_versions={"indicvoicesec": "5.7.0", "asr": result.asr_backend},
    )
