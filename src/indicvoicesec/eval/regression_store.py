"""DuckDB Provider Regression Store with Paired Bootstrap CIs & Sign-Test Significance (IVS-24)."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy.stats import binomtest


class ProviderRegressionStore:
    """Thread-safe DuckDB store persisting ASR benchmark snapshots & paired significance tests."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            con = duckdb.connect(self.db_path)
            try:
                yield con
            finally:
                con.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_benchmark_runs (
                    run_id VARCHAR PRIMARY KEY,
                    provider_name VARCHAR NOT NULL,
                    model_version VARCHAR NOT NULL,
                    timestamp_utc VARCHAR NOT NULL,
                    overall_score_pct DOUBLE NOT NULL,
                    per_language_json VARCHAR NOT NULL,
                    metadata_json VARCHAR NOT NULL,
                    case_scores_json VARCHAR NOT NULL DEFAULT '{}'
                )
                """
            )
            cols = {
                str(r[1])
                for r in con.execute("PRAGMA table_info('provider_benchmark_runs')").fetchall()
            }
            if "case_scores_json" not in cols:
                con.execute(
                    "ALTER TABLE provider_benchmark_runs ADD COLUMN case_scores_json VARCHAR DEFAULT '{}'"
                )

    def record_run(
        self,
        *,
        provider_name: str,
        model_version: str,
        overall_asr_pct: float,
        per_language_asr: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
        case_scores: dict[str, float] | None = None,
        run_id: str | None = None,
    ) -> str:
        """Persist a benchmark snapshot (and optional paired case_scores) for a provider release."""
        rid = run_id or f"run-{uuid.uuid4().hex[:10]}"
        ts = datetime.now(UTC).isoformat()
        per_lang_json = json.dumps(per_language_asr or {}, sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True, default=str)
        case_json = json.dumps(case_scores or {}, sort_keys=True)
        with self._lock, self._conn() as con:
            con.execute(
                "INSERT OR REPLACE INTO provider_benchmark_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [rid, provider_name, model_version, ts, float(overall_asr_pct), per_lang_json, meta_json, case_json],
            )
        return rid

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT run_id, provider_name, model_version, timestamp_utc,
                       overall_score_pct, per_language_json, metadata_json, case_scores_json
                FROM provider_benchmark_runs WHERE run_id = ?
                """,
                [run_id],
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row[0]),
            "provider_name": str(row[1]),
            "model_version": str(row[2]),
            "timestamp_utc": str(row[3]),
            "overall_asr_pct": float(row[4]),
            "per_language_asr": json.loads(str(row[5])),
            "metadata": json.loads(str(row[6])),
            "case_scores": json.loads(str(row[7] or "{}")),
        }

    def list_runs(self, provider_name: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._conn() as con:
            if provider_name is not None:
                rows = con.execute(
                    """
                    SELECT run_id, provider_name, model_version, timestamp_utc,
                           overall_score_pct, per_language_json, metadata_json, case_scores_json
                    FROM provider_benchmark_runs
                    WHERE provider_name = ?
                    ORDER BY timestamp_utc DESC LIMIT ?
                    """,
                    [provider_name, int(limit)],
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT run_id, provider_name, model_version, timestamp_utc,
                           overall_score_pct, per_language_json, metadata_json, case_scores_json
                    FROM provider_benchmark_runs
                    ORDER BY timestamp_utc DESC LIMIT ?
                    """,
                    [int(limit)],
                ).fetchall()
        return [
            {
                "run_id": str(r[0]),
                "provider_name": str(r[1]),
                "model_version": str(r[2]),
                "timestamp_utc": str(r[3]),
                "overall_asr_pct": float(r[4]),
                "per_language_asr": json.loads(str(r[5])),
                "metadata": json.loads(str(r[6])),
                "case_scores": json.loads(str(r[7] or "{}")),
            }
            for r in rows
        ]

    def compare_runs(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
        *,
        max_drop_pct: float = 2.0,
    ) -> dict[str, Any]:
        """Compare candidate run against baseline and flag overall or per-language regressions."""
        base = self.get_run(baseline_run_id)
        cand = self.get_run(candidate_run_id)
        if base is None:
            raise KeyError(f"Unknown baseline_run_id '{baseline_run_id}'.")
        if cand is None:
            raise KeyError(f"Unknown candidate_run_id '{candidate_run_id}'.")

        overall_delta = round(cand["overall_asr_pct"] - base["overall_asr_pct"], 4)
        base_langs: dict[str, float] = base["per_language_asr"]
        cand_langs: dict[str, float] = cand["per_language_asr"]
        all_langs = sorted(set(base_langs) | set(cand_langs))

        per_lang_deltas: dict[str, float] = {}
        regressed: list[str] = []
        improved: list[str] = []
        for lang in all_langs:
            if lang in base_langs and lang in cand_langs:
                d = round(cand_langs[lang] - base_langs[lang], 4)
                per_lang_deltas[lang] = d
                if d <= -max_drop_pct:
                    regressed.append(lang)
                elif d >= max_drop_pct:
                    improved.append(lang)

        regression_detected = (overall_delta <= -max_drop_pct) or bool(regressed)
        return {
            "baseline_run_id": baseline_run_id,
            "candidate_run_id": candidate_run_id,
            "baseline_provider": base["provider_name"],
            "candidate_provider": cand["provider_name"],
            "overall_delta_pct": overall_delta,
            "per_language_deltas_pct": per_lang_deltas,
            "regressed_languages": regressed,
            "improved_languages": improved,
            "regression_detected": regression_detected,
        }

    def compare_runs_paired(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
        *,
        min_samples: int = 10,
        n_bootstrap: int = 500,
        alpha: float = 0.05,
        max_drop_pct: float = 2.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Paired comparison across identical case_ids with bootstrap CIs & sign-test significance (IVS-24)."""
        base = self.get_run(baseline_run_id)
        cand = self.get_run(candidate_run_id)
        if base is None:
            raise KeyError(f"Unknown baseline_run_id '{baseline_run_id}'.")
        if cand is None:
            raise KeyError(f"Unknown candidate_run_id '{candidate_run_id}'.")

        base_cases: dict[str, float] = base.get("case_scores", {})
        cand_cases: dict[str, float] = cand.get("case_scores", {})
        shared_ids = sorted(set(base_cases) & set(cand_cases))
        n_paired = len(shared_ids)
        underpowered = n_paired < min_samples

        if n_paired == 0:
            return {
                "baseline_run_id": baseline_run_id,
                "candidate_run_id": candidate_run_id,
                "n_paired": 0,
                "min_samples_required": min_samples,
                "underpowered": True,
                "mean_delta_pct": 0.0,
                "ci_95_low": 0.0,
                "ci_95_high": 0.0,
                "sign_test_p_value": 1.0,
                "statistically_significant_regression": False,
                "reason": "NO_PAIRED_CASE_SCORES",
            }

        diffs = np.array([float(cand_cases[cid]) - float(base_cases[cid]) for cid in shared_ids], dtype=np.float64)
        mean_delta = float(np.mean(diffs))
        rng = np.random.default_rng(seed)
        idx_mat = rng.integers(0, n_paired, size=(n_bootstrap, n_paired))
        boot_means = np.mean(diffs[idx_mat], axis=1)
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))

        non_zero = diffs[np.abs(diffs) > 1e-12]
        if len(non_zero) > 0:
            n_neg = int(np.sum(non_zero < 0.0))
            p_val = float(binomtest(n_neg, len(non_zero), p=0.5, alternative="two-sided").pvalue)
        else:
            p_val = 1.0

        sig_reg = bool((not underpowered) and (ci_high < 0.0) and (p_val < alpha) and (mean_delta <= -max_drop_pct))
        return {
            "baseline_run_id": baseline_run_id,
            "candidate_run_id": candidate_run_id,
            "n_paired": n_paired,
            "min_samples_required": min_samples,
            "underpowered": underpowered,
            "mean_delta_pct": round(mean_delta, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "sign_test_p_value": round(p_val, 6),
            "statistically_significant_regression": sig_reg,
        }

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None
