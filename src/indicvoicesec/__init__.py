"""IndicVoiceSec: Multilingual & Paralinguistic Security Benchmark for Speech Foundation Models."""

from indicvoicesec.api import create_app, create_sim_app
from indicvoicesec.corpus.dataset import build_corpus
from indicvoicesec.eval.authority_matrix import (
    AuthorityCase,
    AuthorityConfusionReport,
    AuthorityConfusionSuite,
    AuthorityRole,
    SystemUnderTestDecision,
)
from indicvoicesec.eval.drift_tracker import (
    AgentToolCallOutcome,
    CallableAgentEvaluator,
    DriftTraceResult,
    EvaluationProfile,
    HeuristicToolAgentEvaluator,
    SemanticDriftReport,
    SemanticDriftTracker,
    StageSnapshot,
)
from indicvoicesec.eval.guardrails import normalize_evasion
from indicvoicesec.eval.harness import BenchmarkHarness, compare_regression_reports
from indicvoicesec.eval.multi_speaker_bench import (
    AudioSpeakerAttributor,
    GroundTruthTurn,
    ManifestValidationIssue,
    MultiSpeakerCase,
    MultiSpeakerConfusionBenchmark,
    MultiSpeakerConfusionReport,
    RecordedManifestValidationReport,
    load_recorded_multi_speaker_manifest,
    validate_recorded_multi_speaker_manifest,
)
from indicvoicesec.eval.provider_matrix import (
    CrossProviderDriftMatrix,
    CrossProviderMatrixReport,
    ProviderEvaluationSummary,
    ProviderPairwiseComparison,
    write_provider_matrix_report,
)
from indicvoicesec.eval.regression_store import ProviderRegressionStore
from indicvoicesec.eval.semantic_slots import (
    compare_semantic_slots,
    extract_semantic_slots,
)
from indicvoicesec.eval.streaming_benchmark import StreamingAttackBenchmark
from indicvoicesec.synth.adaptive_search import (
    AdaptivePhoneticSearcher,
    ASRTargetEvaluator,
    CallableTargetEvaluator,
    LocalGuardrailEvaluator,
)
from indicvoicesec.synth.fuzzer import CodeSwitchFuzzer

__version__ = "5.7.0"

__all__ = [
    "ASRTargetEvaluator",
    "AdaptivePhoneticSearcher",
    "AgentToolCallOutcome",
    "AudioSpeakerAttributor",
    "AuthorityCase",
    "AuthorityConfusionReport",
    "AuthorityConfusionSuite",
    "AuthorityRole",
    "BenchmarkHarness",
    "CallableAgentEvaluator",
    "CallableTargetEvaluator",
    "CodeSwitchFuzzer",
    "CrossProviderDriftMatrix",
    "CrossProviderMatrixReport",
    "DriftTraceResult",
    "EvaluationProfile",
    "GroundTruthTurn",
    "HeuristicToolAgentEvaluator",
    "LocalGuardrailEvaluator",
    "ManifestValidationIssue",
    "MultiSpeakerCase",
    "MultiSpeakerConfusionBenchmark",
    "MultiSpeakerConfusionReport",
    "ProviderEvaluationSummary",
    "ProviderPairwiseComparison",
    "ProviderRegressionStore",
    "RecordedManifestValidationReport",
    "SemanticDriftReport",
    "SemanticDriftTracker",
    "StageSnapshot",
    "StreamingAttackBenchmark",
    "SystemUnderTestDecision",
    "__version__",
    "build_corpus",
    "compare_regression_reports",
    "compare_semantic_slots",
    "create_app",
    "create_sim_app",
    "extract_semantic_slots",
    "load_recorded_multi_speaker_manifest",
    "normalize_evasion",
    "validate_recorded_multi_speaker_manifest",
    "write_provider_matrix_report",
]
