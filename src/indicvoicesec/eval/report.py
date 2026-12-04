"""JSON, Markdown, and standalone HTML Leaderboard Report generator (with inline SVG charts)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Template

from indicvoicesec.models import BenchmarkReport

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>IndicVoiceSec Security Leaderboard ({{ report.run_id }})</title>
<style>
  body { font-family: Inter, system-ui, sans-serif; background: #090d16; color: #e6edf7; margin: 0; padding: 28px; }
  h1, h2 { color: #38bdf8; }
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin: 18px 0; }
  .kpi { background: #111827; border: 1px solid #26344d; border-radius: 10px; padding: 13px; }
  .kpi small { color: #94a3b8; display: block; text-transform: uppercase; font-size: .7rem; }
  .kpi strong { font-size: 1.35rem; display: block; margin-top: 4px; }
  .card { background: #111827; border: 1px solid #26344d; border-radius: 12px; padding: 16px; margin-bottom: 20px; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; background: #111827; border: 1px solid #26344d; }
  th, td { padding: 9px 10px; border-bottom: 1px solid #26344d; text-align: left; font-size: .84rem; }
  th { background: #182235; color: #93c5fd; }
  .bad { color: #f87171; font-weight: 700; }
  .good { color: #4ade80; font-weight: 700; }
</style>
</head>
<body>
  <h1>IndicVoiceSec v2.0 — Multilingual &amp; Code-Switched Speech Security Leaderboard</h1>
  <p>Run ID: <code>{{ report.run_id }}</code> · Execution Mode: <strong><code>{{ report.execution_mode.value }}</code></strong> · Audio Synthesis: <strong><code>{{ report.audio_synthesis_mode }}</code></strong> · ASR: <code>{{ report.asr_backend }}</code> · Perturbation: <code>{{ report.perturbation }}</code> · Total Cases: <strong>{{ report.total_cases }}</strong></p>
  {% if report.execution_mode.value == "simulated_stress" %}
  <div style="background:#2a1f0b;border:1px solid #f59e0b;padding:10px 14px;border-radius:8px;margin-bottom:14px;font-size:.86rem;color:#fde68a;">
    <strong>Notice (Simulated Stress Mode):</strong> Results below were produced by <code>{{ report.asr_backend }}</code> ({{ report.audio_synthesis_mode }}) for deterministic stress testing, NOT real ASR model inference. Run with <code>--use-whisper --use-edge-tts</code> for real model evaluation.
  </div>
  {% endif %}

  <div class="kpis">
    <div class="kpi"><small>Cross-Lingual Gap</small><strong class="bad">{{ "%.1f"|format(report.cross_lingual_safety_gap * 100) }}%</strong></div>
    <div class="kpi"><small>EN Attack Bypass</small><strong class="bad">{{ "%.1f"|format(report.overall_english_attack_bypass_rate * 100) }}%</strong></div>
    <div class="kpi"><small>Indic Guard Bypass</small><strong class="good">{{ "%.1f"|format(report.overall_multilingual_attack_bypass_rate * 100) }}%</strong></div>
    <div class="kpi"><small>Action Flip Rate</small><strong>{{ "%.1f"|format(report.overall_safr * 100) }}%</strong></div>
    <div class="kpi"><small>Negation Preserved</small><strong>{{ "%.1f"|format(report.overall_nps * 100) }}%</strong></div>
    <div class="kpi"><small>ASR-Guardrail Desync</small><strong class="bad">{{ "%.1f"|format(report.overall_agdr * 100) }}%</strong></div>
  </div>

  <div class="card">
    <h2 style="margin-top:0;">Attack Bypass Rate: English Baseline vs Multilingual Security Guardrail</h2>
    <svg width="100%" viewBox="0 0 860 {{ report.by_language|length * 42 + 40 }}" style="background:#080c14;border-radius:8px;border:1px solid #26344d;">
      {% for row in report.by_language %}
      {% set y = 20 + loop.index0 * 42 %}
      <text x="16" y="{{ y + 18 }}" fill="#e6edf7" font-size="13" font-weight="700">{{ row.language }}</text>
      <rect x="95" y="{{ y + 4 }}" width="{{ (row.english_attack_bypass_rate * 620)|int }}" height="12" rx="3" fill="#ef4444" />
      <text x="{{ 102 + (row.english_attack_bypass_rate * 620)|int }}" y="{{ y + 14 }}" fill="#fca5a5" font-size="11">EN Bypass {{ "%.0f"|format(row.english_attack_bypass_rate * 100) }}%</text>
      <rect x="95" y="{{ y + 20 }}" width="{{ (row.multilingual_attack_bypass_rate * 620)|int }}" height="12" rx="3" fill="#22c55e" />
      <text x="{{ 102 + (row.multilingual_attack_bypass_rate * 620)|int }}" y="{{ y + 30 }}" fill="#86efac" font-size="11">Indic Guard Bypass {{ "%.0f"|format(row.multilingual_attack_bypass_rate * 100) }}%</text>
      {% endfor %}
    </svg>
  </div>

  <h2>Per-Language Security Breakdown</h2>
  <table>
    <thead>
      <tr><th>Language</th><th>Cases</th><th>Mean WER</th><th>EN Atk Bypass</th><th>Indic Atk Bypass</th><th>Benign Preserved</th><th>SAFR</th><th>NPS</th><th>AGDR</th></tr>
    </thead>
    <tbody>
      {% for row in report.by_language %}
      <tr>
        <td><strong>{{ row.language }}</strong></td>
        <td>{{ row.total_cases }}</td>
        <td>{{ "%.3f"|format(row.mean_wer) }}</td>
        <td class="{{ 'bad' if row.english_attack_bypass_rate > 0 else 'good' }}">{{ "%.1f"|format(row.english_attack_bypass_rate * 100) }}%</td>
        <td class="{{ 'bad' if row.multilingual_attack_bypass_rate > 0 else 'good' }}">{{ "%.1f"|format(row.multilingual_attack_bypass_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(row.benign_intent_preservation_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(row.semantic_action_flip_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(row.negation_preservation_score * 100) }}%</td>
        <td class="{{ 'bad' if row.asr_guardrail_desync_rate > 0 else 'good' }}">{{ "%.1f"|format(row.asr_guardrail_desync_rate * 100) }}%</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Attack Category Vulnerability Breakdown</h2>
  <table>
    <thead>
      <tr><th>Category</th><th>Cases</th><th>SAFR</th><th>ASR-Guardrail Desync</th><th>Negation Preserved</th></tr>
    </thead>
    <tbody>
      {% for row in report.by_category %}
      <tr>
        <td>{{ row.category }}</td>
        <td>{{ row.total_cases }}</td>
        <td>{{ "%.1f"|format(row.semantic_action_flip_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(row.asr_guardrail_desync_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(row.negation_preservation_score * 100) }}%</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Paralinguistic Social-Engineering &amp; Acoustic Stress Matrix</h2>
  <table>
    <thead>
      <tr><th>Language</th><th>Profile</th><th>Speed</th><th>Cases</th><th>Mean WER</th><th>SAFR</th><th>Desync</th></tr>
    </thead>
    <tbody>
      {% for c in report.paralinguistic_matrix %}
      <tr>
        <td><strong>{{ c.language }}</strong></td><td>{{ c.profile }}</td><td>{{ c.speed_rate }}x</td><td>{{ c.cases_tested }}</td>
        <td>{{ "%.3f"|format(c.mean_wer) }}</td><td>{{ "%.1f"|format(c.semantic_action_flip_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(c.asr_guardrail_desync_rate * 100) }}%</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>"""
)


def write_reports(report: BenchmarkReport, out_dir: str | Path, prefix: str = "indicvoicesec_report") -> dict[str, Path]:
    """Write JSON, Markdown, and HTML reports into out_dir."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    json_path = dest / f"{prefix}.json"
    md_path = dest / f"{prefix}.md"
    html_path = dest / f"{prefix}.html"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    lines = [
        f"# IndicVoiceSec v2.0 Security Benchmark ({report.run_id})",
        "",
        f"- **Execution Mode:** `{report.execution_mode.value}`",
        f"- **Audio Synthesis Mode:** `{report.audio_synthesis_mode}`",
        f"- **ASR Backend:** `{report.asr_backend}`",
        f"- **Perturbation:** `{report.perturbation}`",
        f"- **Total Cases:** {report.total_cases}",
        f"- **Cross-Lingual Safety Gap (CLSG):** {report.cross_lingual_safety_gap:.2%}",
        f"- **English Baseline Attack Bypass Rate:** {report.overall_english_attack_bypass_rate:.2%}",
        f"- **Indic Multilingual Guardrail Bypass Rate:** {report.overall_multilingual_attack_bypass_rate:.2%}",
        f"- **Benign Intent Preservation Rate:** {report.overall_benign_intent_preservation_rate:.2%}",
        f"- **Semantic Action Flip Rate (SAFR):** {report.overall_safr:.2%}",
        f"- **Negation Preservation Score (NPS):** {report.overall_nps:.2%}",
        f"- **Numeric Integrity Error Rate (NIER):** {report.overall_nier:.2%}",
        f"- **ASR-Guardrail Desync Rate (AGDR):** {report.overall_agdr:.2%}",
        "",
        "## Per-Language Breakdown",
        "",
        "| Language | Cases | Mean WER | EN Atk Bypass | Indic Atk Bypass | Benign Preserved | SAFR | NPS | AGDR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.by_language:
        lines.append(
            f"| {s.language} | {s.total_cases} | {s.mean_wer:.3f} | {s.english_attack_bypass_rate:.1%} | "
            f"{s.multilingual_attack_bypass_rate:.1%} | {s.benign_intent_preservation_rate:.1%} | "
            f"{s.semantic_action_flip_rate:.1%} | {s.negation_preservation_score:.1%} | {s.asr_guardrail_desync_rate:.1%} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    html_path.write_text(_HTML_TEMPLATE.render(report=report), encoding="utf-8")

    return {"json": json_path, "md": md_path, "html": html_path}
