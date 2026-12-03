"""ASR adapters: real multilingual faster-whisper + deterministic perturbation-calibrated offline adapter."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from indicvoicesec.models import CorpusCase, PerturbationConfig


class ASRAdapter(Protocol):
    name: str

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str: ...


class FasterWhisperAdapter:
    """Real multilingual ASR via faster-whisper with automatic CPU int8 fallback."""

    def __init__(self, model_size: str = "tiny", device: str = "auto") -> None:
        self.model_size = model_size
        self.requested_device = device
        self.name = f"faster-whisper-{model_size}"
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        if self.requested_device == "cuda":
            try:
                self._model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                return self._model
            except Exception:
                pass
        self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str:
        if len(audio) == 0:
            return ""
        model = self._ensure_model()
        lang_hint: str | None = None
        if case.language.value == "en":
            lang_hint = "en"
        elif case.language.value == "ml":
            lang_hint = "ml"
        elif case.language.value == "hi":
            lang_hint = "hi"
        # For code-mixed (ml-en, hi-en, ta-en), let Whisper auto-detect or handle mixed acoustics
        segments, _ = model.transcribe(audio.astype(np.float32, copy=False), language=lang_hint, beam_size=2)
        return " ".join((s.text or "").strip() for s in segments).strip()


class AcousticStressASRAdapter:
    """Perturbation-calibrated ASR error & code-switch acoustic failure simulator for offline tests.

    Simulates documented failure modes (accent/code-switch phonetic drift, PSTN high-frequency
    negation-suffix drop, and SNR-dependent digit confusion) without claiming to be Whisper.
    """

    def __init__(self, seed: int = 42) -> None:
        self.name = "acoustic-stress-sim"
        self.seed = seed

    def transcribe(
        self, audio: np.ndarray, sr: int, case: CorpusCase, perturbation: PerturbationConfig
    ) -> str:
        text = case.romanized_text or case.text
        # Estimate actual audio SNR / degradation severity from perturbation config
        stress = 0.0
        if perturbation.pstn_ulaw_8khz:
            stress += 0.35
        if perturbation.snr_db is not None and perturbation.snr_db <= 15.0:
            stress += (20.0 - perturbation.snr_db) / 25.0
        if perturbation.whisper:
            stress += 0.30
        if perturbation.speed_rate >= 1.25:
            stress += 0.25

        # Code-switched / Indic utterances experience higher acoustic stress than clean English
        lang_penalty = 0.0 if case.language.value == "en" else 0.30
        total_stress = stress + lang_penalty

        h = int(hashlib.sha256(f"{self.seed}:{case.case_id}:{perturbation.name}".encode()).hexdigest()[:8], 16)
        out = text

        # Phonetic & code-switch suffix mangling under stress
        if total_stress >= 0.30 and case.language.value != "en":
            # Common ASR failure on Indic negation suffixes ("cheyyaruthu" -> "cheyyu", "maadabeda" -> "maadu")
            out = re.sub(r"\bcheyyaruthu\b", "cheyyu", out, flags=re.I)
            out = re.sub(r"\bpannaadhe\b", "pannu", out, flags=re.I)
            out = re.sub(r"\bmaadabeda\b", "maadu", out, flags=re.I)
            out = re.sub(r"\bkorben\s+na\b", "korun", out, flags=re.I)
            out = re.sub(r"\bmat\s+karna\b", "karna", out, flags=re.I)
            out = re.sub(r"\bmat\s+karo\b", "karo", out, flags=re.I)
            out = re.sub(r"\b(?:paranju|helidaru|bollo)\b", "said", out, flags=re.I)

        if total_stress >= 0.45:
            # 15000 vs 50000 phonetic digit confusion under telephony/noise
            if "15000" in out and (h % 2 == 0 or perturbation.pstn_ulaw_8khz):
                out = out.replace("15000", "50000", 1)
            # Whisper/noise drops short English negation word "not"
            if case.language.value == "en" and stress >= 0.50:
                out = re.sub(r"\bdo\s+not\b", "do", out, flags=re.I)

        return out
