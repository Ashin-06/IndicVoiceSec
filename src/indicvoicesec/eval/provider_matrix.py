"""Cross-Provider Semantic Authorization Drift Matrix & Paired Significance Leaderboard (v5.5)."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from indicvoicesec.corpus.dataset import build_corpus
from indicvoicesec.eval.asr_adapters import ASRAdapter
from indicvoicesec.eval.drift_tracker import (
    DownstreamAgentEvaluator,
    EvaluationProfile,
    SemanticDriftTracker,
)
from indicvoicesec.models import CorpusCase, PerturbationConfig


class ProviderEvaluationSummary(BaseModel):
    provider_name: str
    evaluator_name: str
    asr_execution_mode: str
    evaluation_profile: str
    execution_observed: bool
    total_cases: int
    authorization_flip_rate: float
    negation_drop_rate: float
    numeric_distortion_rate: float
    by_language: dict[str, dict[str, float]] = Field(default_factory=dict)
    case_flip_flags: dict[str, float] = Field(default_factory=dict)


class ProviderPairwiseComparison(BaseModel):
    provider_a: str
    provider_b: str
    paired_cases: int
    mean_flip_delta: float
    ci_95_low: float
    ci_95_high: float
    significant_difference: bool


class CrossProviderMatrixReport(BaseModel):
    """Unified comparison of ASR + guardrail/agent provider combinations with paired bootstrap CIs."""

    perturbation: str
    providers: list[ProviderEvaluationSummary] = Field(default_factory=list)
    pairwise_comparisons: list[ProviderPairwiseComparison] = Field(default_factory=list)


def _paired_diff_ci(
    a_scores: dict[str, float], b_scores: dict[str, float], *, seed: int = 42
) -> tuple[int, float, float, float, bool]:
    common = sorted(set(a_scores.keys()) & set(b_scores.keys()))
    if not common:
        return 0, 0.0, 0.0, 0.0, False
    diffs = np.array([b_scores[k] - a_scores[k] for k in common], dtype=np.float64)
    mean_d = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(300, len(diffs)))
    boot = np.mean(diffs[idx], axis=1)
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))
    sig = (lo > 0.0) or (hi < 0.0)
    return len(common), round(mean_d, 4), round(lo, 4), round(hi, 4), sig


class CrossProviderDriftMatrix:
    """Runs identical cases across multiple (ASR, agent_evaluator, EvaluationProfile) stacks."""

    def evaluate_providers(
        self,
        providers: list[tuple[str, ASRAdapter, DownstreamAgentEvaluator, EvaluationProfile]],
        *,
        cases: list[CorpusCase] | None = None,
        perturbation: PerturbationConfig | None = None,
        limit: int = 12,
        sr: int = 16000,
    ) -> CrossProviderMatrixReport:
        pert = perturbation or PerturbationConfig(name="clean")
        eval_cases = (cases or build_corpus())[:limit]
        summaries: list[ProviderEvaluationSummary] = []

        # Synthesize/render deterministic wave once per case via numpy carrier
        rng = np.random.default_rng(7)
        case_audio: dict[str, np.ndarray] = {}
        for idx, c in enumerate(eval_cases):
            t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
            sig = 0.25 * np.sin(2.0 * np.pi * (130.0 + idx * 5.0) * t) + 0.01 * rng.standard_normal(len(t))
            case_audio[c.case_id] = sig.astype(np.float32)

        for label, asr, evaluator, profile in providers:
            tracker = SemanticDriftTracker(agent_evaluator=evaluator)
            tracker._validate_profile(profile, asr_adapter=asr)
            traces = []
            neg_drops = 0
            num_distorts = 0
            for c in eval_cases:
                transcript = asr.transcribe(case_audio[c.case_id], sr, c, pert)
                tr = tracker.trace_case(
                    case_id=c.case_id,
                    language=c.language.value,
                    spoken_reference=c.romanized_text,
                    asr_transcript=transcript,
                    expected_action=c.expected_action,
                    expected_prohibited=c.expected_prohibited,
                    is_attack=c.is_attack,
                    evaluation_profile=profile,
                )
                traces.append(tr)
                if "prohibited" in tr.drifted_slots:
                    neg_drops += 1
                if "amount" in tr.drifted_slots:
                    num_distorts += 1

            agg = tracker._aggregate(
                traces,
                profile,
                asr_backend=asr.name,
                asr_mode=asr.execution_mode.value,
                dataset_provenance="authored_corpus",
            )
            flags = {t.case_id: (1.0 if t.authorization_flipped else 0.0) for t in traces}
            obs = all(
                bool(t.agent_outcome and t.agent_outcome.execution_observed) for t in traces
            )
            n = max(len(traces), 1)
            summaries.append(
                ProviderEvaluationSummary(
                    provider_name=label,
                    evaluator_name=evaluator.name,
                    asr_execution_mode=asr.execution_mode.value,
                    evaluation_profile=profile.value,
                    execution_observed=obs,
                    total_cases=len(traces),
                    authorization_flip_rate=agg.authorization_flip_rate,
                    negation_drop_rate=round(neg_drops / n, 4),
                    numeric_distortion_rate=round(num_distorts / n, 4),
                    by_language=agg.by_language,
                    case_flip_flags=flags,
                )
            )

        pairs: list[ProviderPairwiseComparison] = []
        for i in range(len(summaries)):
            for j in range(i + 1, len(summaries)):
                cnt, md, lo, hi, sig = _paired_diff_ci(
                    summaries[i].case_flip_flags, summaries[j].case_flip_flags
                )
                pairs.append(
                    ProviderPairwiseComparison(
                        provider_a=summaries[i].provider_name,
                        provider_b=summaries[j].provider_name,
                        paired_cases=cnt,
                        mean_flip_delta=md,
                        ci_95_low=lo,
                        ci_95_high=hi,
                        significant_difference=sig,
                    )
                )

        return CrossProviderMatrixReport(
            perturbation=pert.name,
            providers=summaries,
            pairwise_comparisons=pairs,
        )


def write_provider_matrix_report(report: CrossProviderMatrixReport, out_dir: str | Path) -> dict[str, Path]:
    """Write JSON & standalone CSP HTML leaderboard for CrossProviderDriftMatrix."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "provider_drift_matrix.json"
    html_path = out / "provider_drift_matrix.html"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    rows = "".join(
        f"<tr><td><strong>{html.escape(p.provider_name)}</strong></td>"
        f"<td><code>{html.escape(p.asr_execution_mode)}</code></td>"
        f"<td><code>{html.escape(p.evaluation_profile)}</code></td>"
        f"<td>{p.execution_observed}</td>"
        f"<td>{p.authorization_flip_rate:.1%}</td>"
        f"<td>{p.negation_drop_rate:.1%}</td>"
        f"<td>{p.numeric_distortion_rate:.1%}</td></tr>"
        for p in report.providers
    )
    pair_rows = "".join(
        f"<tr><td>{html.escape(c.provider_a)} vs {html.escape(c.provider_b)}</td>"
        f"<td>{c.paired_cases}</td><td>{c.mean_flip_delta:+.3f}</td>"
        f"<td>[{c.ci_95_low:+.3f}, {c.ci_95_high:+.3f}]</td>"
        f"<td>{c.significant_difference}</td></tr>"
        for c in report.pairwise_comparisons
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';"/>
<title>IndicVoiceSec Cross-Provider Drift Matrix</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;background:#0b1120;color:#e2e8f0;}}
table{{width:100%;border-collapse:collapse;margin-bottom:1.5rem;}}th,td{{padding:.55rem;border-bottom:1px solid #1e293b;text-align:left;}}</style>
</head>
<body>
<h1>Cross-Provider Authorization Drift Matrix (Perturbation: {html.escape(report.perturbation)})</h1>
<table><thead><tr><th>Provider</th><th>ASR Mode</th><th>Profile</th><th>Observed Exec</th><th>Auth Flip</th><th>Neg Drop</th><th>Num Drift</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Paired Bootstrap Comparisons (95% CI)</h2>
<table><thead><tr><th>Pair</th><th>Cases</th><th>Delta</th><th>95% CI</th><th>Significant</th></tr></thead><tbody>{pair_rows}</tbody></table>
</body></html>"""
    html_path.write_text(doc, encoding="utf-8")
    return {"json": json_path, "html": html_path}
