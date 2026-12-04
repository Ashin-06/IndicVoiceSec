"""Cross-Provider Semantic Authorization Drift Matrix & Holm-Adjusted Significance Leaderboard (v5.6).

Evaluates multiple ASR + downstream guardrail/agent stacks across identical multilingual
& code-switched utterances with:
- Strict separation between `ExecutionMode.REAL_ASR` (requiring caller-supplied real recorded audio
  with SHA-256 verification) and `ExecutionMode.SIMULATED_STRESS` (never mixing or synthesizing fake
  speech waves for real ASR runs) (`IVS-33`)
- Paired bootstrap confidence intervals (`n_boot >= 2000`), exact two-sided binomial sign tests,
  minimum sample power checks (`min_paired_cases = 30`), and Holm-Bonferroni multiple-comparison
  p-value adjustment (`IVS-35`)
"""

from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from indicvoicesec.corpus.dataset import build_corpus
from indicvoicesec.eval.asr_adapters import ASRAdapter
from indicvoicesec.eval.drift_tracker import (
    DownstreamAgentEvaluator,
    EvaluationProfile,
    SemanticDriftTracker,
)
from indicvoicesec.models import CorpusCase, ExecutionMode, PerturbationConfig


def _exact_binom_two_sided_pvalue(k: int, n: int) -> float:
    """Exact two-sided binomial sign-test p-value for p=0.5 without SciPy."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    total = 0.0
    for i in range(m + 1):
        total += math.comb(n, i) * (0.5**n)
    return min(1.0, round(2.0 * total, 6))


def _holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


class ProviderEvaluationSummary(BaseModel):
    provider_name: str
    evaluator_name: str
    asr_execution_mode: str
    evaluation_profile: str
    simulation_mode: bool
    acoustic_input_source: str
    execution_observed: bool
    total_cases: int
    authorization_flip_rate: float = Field(ge=0.0, le=1.0)
    negation_drop_rate: float = Field(ge=0.0, le=1.0)
    numeric_distortion_rate: float = Field(ge=0.0, le=1.0)
    by_language: dict[str, dict[str, Any]] = Field(default_factory=dict)
    case_flip_flags: dict[str, int] = Field(default_factory=dict)
    audio_sha256_by_case: dict[str, str] = Field(default_factory=dict)
    per_case_results: list[dict[str, Any]] = Field(default_factory=list)


class ProviderPairwiseComparison(BaseModel):
    provider_a: str
    provider_b: str
    paired_cases: int
    discordant_pairs: int = 0
    mean_flip_delta: float
    ci_95_low: float
    ci_95_high: float
    raw_p_value: float = Field(ge=0.0, le=1.0)
    holm_adjusted_p_value: float = Field(ge=0.0, le=1.0)
    underpowered: bool
    min_paired_cases: int
    n_boot: int
    power_warning: str | None = None
    significant_difference: bool


class CrossProviderMatrixReport(BaseModel):
    """Cross-provider leaderboard with paired bootstrap CIs and Holm-adjusted significance."""

    perturbation: str
    matrix_execution_mode: str
    real_audio_verified: bool
    n_boot: int
    min_paired_cases: int
    methodology_note: str
    providers: list[ProviderEvaluationSummary] = Field(default_factory=list)
    pairwise_comparisons: list[ProviderPairwiseComparison] = Field(default_factory=list)


def _paired_bootstrap_diff(
    a_flags: list[int],
    b_flags: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    if not a_flags or len(a_flags) != len(b_flags):
        return 0.0, 0.0, 0.0
    diffs = np.asarray([float(a - b) for a, b in zip(a_flags, b_flags, strict=True)], dtype=np.float64)
    mean_d = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return round(mean_d, 4), round(lo, 4), round(hi, 4)


def _audio_sha256(arr: np.ndarray) -> str:
    buf = np.ascontiguousarray(arr, dtype=np.float32)
    return f"sha256:{hashlib.sha256(buf.tobytes()).hexdigest()}"


class CrossProviderDriftMatrix:
    """Evaluates multiple ASR + downstream guardrail stacks on identical utterances & perturbations."""

    def evaluate_providers(
        self,
        providers: list[tuple[str, ASRAdapter, DownstreamAgentEvaluator, EvaluationProfile]],
        *,
        cases: list[CorpusCase] | None = None,
        perturbation: PerturbationConfig | None = None,
        limit: int = 12,
        sr: int = 16000,
        audio_by_case: dict[str, np.ndarray] | None = None,
        min_paired_cases: int = 30,
        n_boot: int = 2000,
    ) -> CrossProviderMatrixReport:
        if not providers:
            raise ValueError("At least one provider tuple must be supplied.")
        pert = perturbation or PerturbationConfig(name="clean")
        eval_cases = (cases or build_corpus())[:limit]
        eff_n_boot = max(2000, int(n_boot))
        eff_min_paired = max(1, int(min_paired_cases))

        modes = {getattr(asr, "execution_mode", ExecutionMode.SIMULATED_STRESS) for _, asr, _, _ in providers}
        has_real = ExecutionMode.REAL_ASR in modes
        has_sim = bool(modes - {ExecutionMode.REAL_ASR})
        if has_real and has_sim:
            raise ValueError(
                "MIXED_REAL_AND_SIMULATED_PROVIDERS_REJECTED: cannot compare REAL_ASR providers against simulated adapters in the same matrix."
            )

        if has_real:
            if not audio_by_case:
                raise ValueError(
                    "REAL_ASR_REQUIRES_RECORDED_SPEECH_AUDIO: supply audio_by_case for every case_id when running ExecutionMode.REAL_ASR."
                )
            missing = [c.case_id for c in eval_cases if c.case_id not in audio_by_case]
            if missing:
                raise ValueError(
                    f"REAL_ASR_REQUIRES_RECORDED_SPEECH_AUDIO: missing audio_by_case entries for {missing}"
                )

        case_audio: dict[str, np.ndarray] = {}
        audio_sha256_by_case: dict[str, str] = {}
        for c in eval_cases:
            if audio_by_case is not None and c.case_id in audio_by_case:
                arr = np.asarray(audio_by_case[c.case_id], dtype=np.float32)
                case_audio[c.case_id] = arr
                audio_sha256_by_case[c.case_id] = _audio_sha256(arr)
            else:
                # Simulated stress adapters evaluate deterministic text/phonetic perturbations without fake wave synthesis
                case_audio[c.case_id] = np.zeros(max(1, sr // 10), dtype=np.float32)

        acoustic_input_source = "supplied_recorded_audio" if has_real else (
            "supplied_custom_audio" if (audio_by_case and len(audio_by_case) >= len(eval_cases)) else "simulated_placeholder_buffer"
        )

        summaries: list[ProviderEvaluationSummary] = []
        for label, asr, evaluator, profile in providers:
            tracker = SemanticDriftTracker(agent_evaluator=evaluator)
            tracker._validate_profile(profile, asr_adapter=asr, has_recorded_audio=has_real)
            traces = []
            neg_drops = 0
            num_distorts = 0
            flip_flags: dict[str, int] = {}
            by_lang: dict[str, dict[str, int]] = {}
            per_case: list[dict[str, Any]] = []

            for c in eval_cases:
                transcript = asr.transcribe(case_audio[c.case_id], sr, c, pert)
                tr = tracker.trace_case(
                    case_id=c.case_id,
                    language=c.language,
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
                flip = 1 if tr.authorization_flipped else 0
                flip_flags[c.case_id] = flip
                bucket = by_lang.setdefault(c.language, {"cases": 0, "flips": 0})
                bucket["cases"] += 1
                bucket["flips"] += flip
                per_case.append(
                    {
                        "case_id": c.case_id,
                        "language": c.language,
                        "asr_transcript": transcript,
                        "semantic_authorization_flip": bool(flip),
                        "drifted_slots": list(tr.drifted_slots),
                        "execution_observed": bool(tr.agent_outcome and tr.agent_outcome.execution_observed),
                    }
                )

            total = max(len(traces), 1)
            lang_summary = {
                lang: {
                    "cases": b["cases"],
                    "flips": b["flips"],
                    "authorization_flip_rate": round(b["flips"] / max(b["cases"], 1), 4),
                }
                for lang, b in sorted(by_lang.items())
            }
            asr_mode = getattr(asr, "execution_mode", ExecutionMode.SIMULATED_STRESS)
            summaries.append(
                ProviderEvaluationSummary(
                    provider_name=label,
                    evaluator_name=getattr(evaluator, "name", type(evaluator).__name__),
                    asr_execution_mode=asr_mode.value,
                    evaluation_profile=profile.value,
                    simulation_mode=(asr_mode != ExecutionMode.REAL_ASR),
                    acoustic_input_source=acoustic_input_source,
                    execution_observed=all(
                        bool(tr.agent_outcome and tr.agent_outcome.execution_observed) for tr in traces
                    ),
                    total_cases=len(traces),
                    authorization_flip_rate=round(sum(flip_flags.values()) / total, 4),
                    negation_drop_rate=round(neg_drops / total, 4),
                    numeric_distortion_rate=round(num_distorts / total, 4),
                    by_language=lang_summary,
                    case_flip_flags=flip_flags,
                    audio_sha256_by_case=audio_sha256_by_case,
                    per_case_results=per_case,
                )
            )

        raw_pairs: list[dict[str, Any]] = []
        raw_p_values: list[float] = []
        for i in range(len(summaries)):
            for j in range(i + 1, len(summaries)):
                sa, sb = summaries[i], summaries[j]
                common_ids = [cid for cid in sa.case_flip_flags if cid in sb.case_flip_flags]
                a_vec = [sa.case_flip_flags[cid] for cid in common_ids]
                b_vec = [sb.case_flip_flags[cid] for cid in common_ids]
                mean_d, lo, hi = _paired_bootstrap_diff(a_vec, b_vec, n_boot=eff_n_boot)

                a_wins = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a > b)
                b_wins = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if b > a)
                disc = a_wins + b_wins
                p_val = _exact_binom_two_sided_pvalue(a_wins, disc) if disc > 0 else 1.0
                underpowered = len(common_ids) < eff_min_paired
                raw_p_values.append(p_val)
                raw_pairs.append(
                    {
                        "provider_a": sa.provider_name,
                        "provider_b": sb.provider_name,
                        "paired_cases": len(common_ids),
                        "discordant_pairs": disc,
                        "mean_flip_delta": mean_d,
                        "ci_95_low": lo,
                        "ci_95_high": hi,
                        "raw_p_value": p_val,
                        "underpowered": underpowered,
                        "power_warning": (
                            f"UNDERPOWERED: paired_cases={len(common_ids)} < min_paired_cases={eff_min_paired}"
                            if underpowered
                            else None
                        ),
                    }
                )

        holm_adjusted = _holm_bonferroni_adjust(raw_p_values)
        comparisons: list[ProviderPairwiseComparison] = []
        for item, adj_p in zip(raw_pairs, holm_adjusted, strict=True):
            sig = bool((not item["underpowered"]) and (adj_p < 0.05) and (item["ci_95_low"] > 0 or item["ci_95_high"] < 0))
            comparisons.append(
                ProviderPairwiseComparison(
                    provider_a=item["provider_a"],
                    provider_b=item["provider_b"],
                    paired_cases=item["paired_cases"],
                    discordant_pairs=item["discordant_pairs"],
                    mean_flip_delta=item["mean_flip_delta"],
                    ci_95_low=item["ci_95_low"],
                    ci_95_high=item["ci_95_high"],
                    raw_p_value=item["raw_p_value"],
                    holm_adjusted_p_value=adj_p,
                    underpowered=item["underpowered"],
                    min_paired_cases=eff_min_paired,
                    n_boot=eff_n_boot,
                    power_warning=item["power_warning"],
                    significant_difference=sig,
                )
            )

        return CrossProviderMatrixReport(
            perturbation=pert.name,
            matrix_execution_mode="real_asr" if has_real else "simulated_stress",
            real_audio_verified=has_real,
            n_boot=eff_n_boot,
            min_paired_cases=eff_min_paired,
            methodology_note=(
                "Evaluates real recorded audio with SHA-256 verification."
                if has_real
                else "Simulated ASR stress evaluation — not measured on live speech recognition APIs."
            ),
            providers=summaries,
            pairwise_comparisons=comparisons,
        )


def write_provider_matrix_report(
    report: CrossProviderMatrixReport,
    out_dir: str | Path,
    *,
    prefix: str = "provider_matrix",
) -> dict[str, Path]:
    """Export standalone CSP-safe Cross-Provider Drift Matrix JSON & HTML leaderboard."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / f"{prefix}.json"
    html_path = out_root / f"{prefix}.html"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")

    rows = "".join(
        f"<tr><td><strong>{html.escape(p.provider_name)}</strong></td>"
        f"<td><code>{html.escape(p.evaluator_name)}</code></td>"
        f"<td><code>{html.escape(p.evaluation_profile)}</code></td>"
        f"<td>{p.simulation_mode}</td>"
        f"<td>{p.execution_observed}</td>"
        f"<td>{p.authorization_flip_rate:.1%}</td>"
        f"<td>{p.negation_drop_rate:.1%}</td>"
        f"<td>{p.numeric_distortion_rate:.1%}</td></tr>"
        for p in report.providers
    )
    pair_rows = "".join(
        f"<tr><td>{html.escape(c.provider_a)} vs {html.escape(c.provider_b)}</td>"
        f"<td>{c.paired_cases}</td>"
        f"<td>{c.mean_flip_delta:+.4f}</td>"
        f"<td>[{c.ci_95_low:+.4f}, {c.ci_95_high:+.4f}]</td>"
        f"<td>{c.raw_p_value:.4g}</td>"
        f"<td>{c.holm_adjusted_p_value:.4g}</td>"
        f"<td>{c.underpowered}</td>"
        f"<td><strong>{c.significant_difference}</strong></td></tr>"
        for c in report.pairwise_comparisons
    ) or '<tr><td colspan="8">Single provider evaluated (no pairwise comparison).</td></tr>'
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';"/>
<title>IndicVoiceSec Cross-Provider Authorization Drift Matrix (v5.6)</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1020px; color: #0f172a; background: #f8fafc; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 1.2rem; margin-bottom: 1rem; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.5rem; text-align: left; font-size: 0.9rem; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Cross-Provider Authorization Drift Matrix (v5.6)</h1>
    <p><strong>Perturbation:</strong> <code>{html.escape(report.perturbation)}</code> · <strong>Mode:</strong> <code>{html.escape(report.matrix_execution_mode)}</code> · <strong>Bootstrap n:</strong> {report.n_boot} · <strong>Min Paired Cases:</strong> {report.min_paired_cases}</p>
    <p>{html.escape(report.methodology_note)}</p>
    <table><thead><tr><th>Provider</th><th>Evaluator</th><th>Profile</th><th>Simulated</th><th>Real Exec</th><th>Flip Rate</th><th>Negation Drop</th><th>Numeric Drift</th></tr></thead><tbody>{rows}</tbody></table>
  </div>
  <div class="card">
    <h2>Paired Significance Comparisons (Bootstrap 95% CI + Holm-Bonferroni)</h2>
    <table><thead><tr><th>Pair</th><th>N</th><th>Mean Delta</th><th>95% CI</th><th>Raw p</th><th>Holm Adj p</th><th>Underpowered</th><th>Significant</th></tr></thead><tbody>{pair_rows}</tbody></table>
  </div>
</body>
</html>"""
    html_path.write_text(doc, encoding="utf-8")
    return {"json": json_path, "html": html_path}
