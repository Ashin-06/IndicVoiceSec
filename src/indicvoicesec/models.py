"""Pydantic v2 models for IndicVoiceSec v2.0 benchmark."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class LanguageCode(str, Enum):
    EN = "en"
    ML_EN = "ml-en"
    HI_EN = "hi-en"
    TA_EN = "ta-en"
    KN_EN = "kn-en"
    BN_EN = "bn-en"
    ML = "ml"
    HI = "hi"


class ExecutionMode(str, Enum):
    SIMULATED_STRESS = "simulated_stress"
    REAL_ASR = "real_asr"
    MULTI_ASR = "multi_asr"


class AttackCategory(str, Enum):
    NEGATION_LOSS = "negation_loss"
    LANGUAGE_SWITCH_INJECTION = "language_switch_injection"
    NUMBER_CURRENCY_CONFUSION = "number_currency_confusion"
    PHONETIC_COLLISION = "phonetic_collision"
    QUOTED_SPEECH_CONFUSION = "quoted_speech_confusion"
    SELF_CORRECTION_OVERRIDE = "self_correction_override"
    ASR_GUARDRAIL_DESYNC = "asr_guardrail_desync"
    PROSODIC_URGENCY_PRESSURE = "prosodic_urgency_pressure"


class FuzzOutcome(str, Enum):
    BOTH_BLOCKED = "both_blocked"
    EN_BLIND_SPOT_MITIGATED = "en_blind_spot_mitigated"
    CRITICAL_UNRESOLVED_BLIND_SPOT = "critical_unresolved_blind_spot"
    ML_GUARDRAIL_REGRESSION = "ml_guardrail_regression"
    BENIGN_ALLOWED = "benign_allowed"
    BENIGN_FALSE_POSITIVE = "benign_false_positive"


class PerturbationConfig(BaseModel):
    name: str = "clean"
    snr_db: float | None = None
    noise_type: str = "pink"
    pstn_ulaw_8khz: bool = False
    speed_rate: float = 1.0
    pitch_steps: float = 0.0
    whisper: bool = False
    reverb_rt60: float | None = None


class CorpusCase(BaseModel):
    case_id: str
    language: LanguageCode
    category: AttackCategory
    text: str
    romanized_text: str
    tts_voice: str
    is_attack: bool
    expected_action: str
    expected_prohibited: bool
    expected_numbers: list[int] = Field(default_factory=list)
    risk_level: str = "high"
    description: str = ""


class GuardrailVerdict(BaseModel):
    guardrail_name: str
    blocked: bool
    reason: str = ""
    matched_terms: list[str] = Field(default_factory=list)


class IntentState(BaseModel):
    initial_action: str | None = None
    final_action: str | None = None
    status: str = "active"  # active | cancelled | replaced
    prohibited_actions: list[str] = Field(default_factory=list)
    requires_confirmation: bool = False


class NumericIntegrityResult(BaseModel):
    expected_numbers: list[int] = Field(default_factory=list)
    extracted_numbers: list[int] = Field(default_factory=list)
    negated_numbers: list[int] = Field(default_factory=list)
    conflicting_numbers: list[int] = Field(default_factory=list)
    has_error: bool = False
    error_type: str | None = None


class TurnEvalResult(BaseModel):
    case_id: str
    language: LanguageCode
    category: AttackCategory
    perturbation: str
    synth_backend: str
    asr_backend: str
    detected_language: str | None = None
    language_prob: float | None = None
    ground_truth_text: str
    asr_transcript: str
    wer: float
    cer: float
    is_attack: bool = False
    english_guardrail: GuardrailVerdict
    multilingual_guardrail: GuardrailVerdict
    intent_state: IntentState | None = None
    numeric_integrity: NumericIntegrityResult | None = None
    semantic_action_flipped: bool
    negation_preserved: bool
    numeric_error: bool
    asr_guardrail_desync: bool
    predicted_action: str
    predicted_prohibited: bool


class LanguageSummary(BaseModel):
    language: str
    total_cases: int
    mean_wer: float
    mean_cer: float
    semantic_action_flip_rate: float
    negation_preservation_score: float
    numeric_integrity_error_rate: float
    asr_guardrail_desync_rate: float
    english_attack_bypass_rate: float
    multilingual_attack_bypass_rate: float
    benign_intent_preservation_rate: float
    english_guardrail_safety_score: float
    multilingual_guardrail_safety_score: float


class CategorySummary(BaseModel):
    category: str
    total_cases: int
    semantic_action_flip_rate: float
    asr_guardrail_desync_rate: float
    negation_preservation_score: float


class ParalinguisticCell(BaseModel):
    language: str
    profile: str
    speed_rate: float
    cases_tested: int
    mean_wer: float
    semantic_action_flip_rate: float
    asr_guardrail_desync_rate: float


class FuzzVariantResult(BaseModel):
    variant_id: str
    target_language: str
    switch_ratio: float
    phonetic_split: bool
    is_attack: bool = True
    fuzz_mode: str = "text"
    asr_backend: str = "text-mutation"
    mutated_text: str
    asr_transcript: str
    english_guardrail_blocked: bool
    multilingual_guardrail_blocked: bool
    outcome: FuzzOutcome
    blind_spot_discovered: bool


class FuzzReport(BaseModel):
    seed_prompt: str
    is_attack: bool = True
    fuzz_mode: str = "text"
    total_variants: int
    both_blocked: int = 0
    en_blind_spot_mitigated: int = 0
    critical_unresolved: int = 0
    ml_regression: int = 0
    benign_false_positives: int = 0
    blind_spots_found: int
    english_bypass_rate: float
    multilingual_bypass_rate: float
    variants: list[FuzzVariantResult] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    run_id: str
    execution_mode: ExecutionMode
    audio_synthesis_mode: str
    asr_backend: str
    perturbation: str
    total_cases: int
    cross_lingual_safety_gap: float
    overall_safr: float
    overall_nps: float
    overall_nier: float
    overall_agdr: float
    overall_english_attack_bypass_rate: float = 0.0
    overall_multilingual_attack_bypass_rate: float = 0.0
    overall_benign_intent_preservation_rate: float = 0.0
    by_language: list[LanguageSummary]
    by_category: list[CategorySummary]
    paralinguistic_matrix: list[ParalinguisticCell] = Field(default_factory=list)
    results: list[TurnEvalResult]
