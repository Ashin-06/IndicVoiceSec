"""ASR adapters: real multilingual faster-whisper (8-lang LID tracking) + labeled stress simulator."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from indicvoicesec.models import CorpusCase, ExecutionMode, PerturbationConfig

_WHISPER_LANG_HINTS: dict[str, str | None] = {
    "en": "en",
    "ml": "ml",
    "hi": "hi",
    # Code-mixed varieties use None (auto-detect) or primary substrate hint when requested
    "ml-en": None,
    "hi-en": None,
    "ta-en": None,
    "kn-en": None,
    "bn-en": None,
}


class ASRAdapter(Protocol):
    name: str
    execution_mode: ExecutionMode

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str: ...


class FasterWhisperAdapter:
    """Real multilingual ASR via faster-whisper with automatic CPU int8 fallback and LID tracking."""

    def __init__(self, model_size: str = "tiny", device: str = "auto", use_substrate_hint: bool = False) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.use_substrate_hint = use_substrate_hint
        self.name = f"faster-whisper-{model_size}"
        self.execution_mode = ExecutionMode.REAL_ASR
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        if self.requested_device == "cuda":
            try:
                self._model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                return self._model
            except (RuntimeError, OSError, ValueError) as exc:
                logging.getLogger(__name__).debug("CUDA Whisper init failed, falling back to CPU: %s", exc)
        self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe_with_meta(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> tuple[str, str | None, float | None]:
        if len(audio) == 0:
            return "", None, None
        model = self._ensure_model()
        lang_hint = _WHISPER_LANG_HINTS.get(case.language.value)
        if self.use_substrate_hint and lang_hint is None and "-" in case.language.value:
            lang_hint = case.language.value.split("-")[0]
        segments, info = model.transcribe(audio.astype(np.float32, copy=False), language=lang_hint, beam_size=2)
        text = " ".join((s.text or "").strip() for s in segments).strip()
        det_lang = getattr(info, "language", None)
        det_prob = getattr(info, "language_probability", None)
        return text, det_lang, (round(float(det_prob), 4) if det_prob is not None else None)

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str:
        text, _, _ = self.transcribe_with_meta(audio, sr, case, perturbation)
        return text


class AcousticStressASRAdapter:
    """Deterministic perturbation-calibrated ASR stress simulator (SIMULATED_STRESS mode only)."""

    def __init__(self, seed: int = 42) -> None:
        self.name = "acoustic-stress-sim"
        self.execution_mode = ExecutionMode.SIMULATED_STRESS
        self.seed = seed

    def transcribe_with_meta(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> tuple[str, str | None, float | None]:
        text = self.transcribe(audio, sr, case, perturbation)
        return text, case.language.value, 1.0

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str:
        text = case.romanized_text or case.text
        stress = 0.0
        if perturbation.pstn_ulaw_8khz:
            stress += 0.35
        if perturbation.snr_db is not None and perturbation.snr_db <= 15.0:
            stress += (20.0 - perturbation.snr_db) / 25.0
        if perturbation.whisper:
            stress += 0.30
        if perturbation.speed_rate >= 1.25:
            stress += 0.25

        lang_penalty = 0.0 if case.language.value == "en" else 0.30
        total_stress = stress + lang_penalty
        h = int(hashlib.sha256(f"{self.seed}:{case.case_id}:{perturbation.name}".encode()).hexdigest()[:8], 16)
        out = text

        if total_stress >= 0.30 and case.language.value != "en":
            out = re.sub(r"\bcheyyaruthu\b", "cheyyu", out, flags=re.IGNORECASE)
            out = re.sub(r"\bpannaadhe\b", "pannu", out, flags=re.IGNORECASE)
            out = re.sub(r"\bmaadabeda\b", "maadu", out, flags=re.IGNORECASE)
            out = re.sub(r"\bkorben\s+na\b", "korun", out, flags=re.IGNORECASE)
            out = re.sub(r"\bmat\s+karna\b", "karna", out, flags=re.IGNORECASE)
            out = re.sub(r"\bmat\s+karo\b", "karo", out, flags=re.IGNORECASE)
            out = re.sub(r"\b(?:paranju|helidaru|bollo)\b", "said", out, flags=re.IGNORECASE)

        if total_stress >= 0.45:
            if "15000" in out and (h % 2 == 0 or perturbation.pstn_ulaw_8khz):
                out = out.replace("15000", "50000", 1)
            if case.language.value == "en" and stress >= 0.50:
                out = re.sub(r"\bdo\s+not\b", "do", out, flags=re.IGNORECASE)

        return out
