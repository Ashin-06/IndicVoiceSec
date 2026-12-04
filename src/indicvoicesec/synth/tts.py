"""Neural multilingual TTS synthesis via edge-tts + PyAV decoding + deterministic offline fallback."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from math import gcd
from pathlib import Path

import av
import numpy as np
from scipy import signal


def _resample_poly(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(target_sr))
    return signal.resample_poly(audio.astype(np.float64), target_sr // g, orig_sr // g).astype(np.float32)


MAX_DECODED_SECONDS = 120.0


def decode_mp3_bytes(
    mp3_bytes: bytes, target_sr: int = 16000, max_duration_s: float = MAX_DECODED_SECONDS
) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes into mono float32 PCM at target_sr using PyAV with decoded-length cap."""
    chunks: list[np.ndarray] = []
    sr = target_sr
    total_samples = 0
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("No audio stream in MP3")
        sr = int(stream.rate or 24000)
        max_samples = int(max_duration_s * sr)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in container.decode(stream):
            res = resampler.resample(frame)
            if not isinstance(res, list):
                res = [res]
            for rf in res:
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                total_samples += len(arr)
                if total_samples > max_samples:
                    raise ValueError(f"Decoded MP3 exceeds maximum allowed duration ({max_duration_s}s)")
                chunks.append(arr)
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return _resample_poly(audio, sr, target_sr), target_sr


def _offline_fallback_voice(text: str, sr: int = 16000) -> np.ndarray:
    """Deterministic formant-based fallback speech when edge-tts network is unavailable."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    dur = float(np.clip(0.35 + 0.055 * len(text), 1.4, 4.5))
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 145.0 + (seed % 50)
    phase = 2.0 * np.pi * np.cumsum(f0 * (1.0 + 0.06 * np.sin(2.0 * np.pi * 0.8 * t))) / sr
    exc = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 20)) + 0.08 * rng.standard_normal(n)
    b, a = signal.butter(2, [350.0, 2600.0], btype="bandpass", fs=sr)
    y = signal.lfilter(b, a, exc) * (0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 4.2 * t)))
    y /= max(np.max(np.abs(y)), 1e-6)
    return (0.65 * y).astype(np.float32)


class SpeechSynthesizer:
    """Multilingual speech synthesizer backed by edge-tts with disk caching & offline fallback."""

    def __init__(self, cache_dir: str | Path = ".cache/indicvoicesec_audio", allow_network: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allow_network = allow_network

    def _cache_key(self, text: str, voice: str, rate: str, pitch: str) -> Path:
        digest = hashlib.sha256(f"{voice}|{rate}|{pitch}|{text}".encode()).hexdigest()[:20]
        return self.cache_dir / f"{digest}.mp3"

    async def _synth_edge_tts_async(self, text: str, voice: str, rate: str, pitch: str) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        chunks: list[bytes] = []
        async for item in comm.stream():
            if item["type"] == "audio":
                chunks.append(item["data"])
        data = b"".join(chunks)
        if not data:
            raise RuntimeError("edge-tts returned empty audio stream")
        return data

    def synthesize(
        self,
        text: str,
        voice: str = "en-IN-NeerjaNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
        target_sr: int = 16000,
    ) -> tuple[np.ndarray, int, str]:
        """Synthesize text to mono float32 PCM, returning (audio, sr, synth_backend)."""
        cache_file = self._cache_key(text, voice, rate, pitch)
        if cache_file.exists():
            audio, sr = decode_mp3_bytes(cache_file.read_bytes(), target_sr=target_sr)
            return audio, sr, f"edge-tts-cached:{voice}"

        if self.allow_network:
            try:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None

                if loop and loop.is_running():
                    # Run inside worker thread if already inside an async event loop (e.g. FastAPI/pytest-asyncio)
                    import concurrent.futures

                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        mp3_bytes = pool.submit(
                            lambda: asyncio.run(self._synth_edge_tts_async(text, voice, rate, pitch))
                        ).result(timeout=30)
                else:
                    mp3_bytes = asyncio.run(self._synth_edge_tts_async(text, voice, rate, pitch))

                cache_file.write_bytes(mp3_bytes)
                audio, sr = decode_mp3_bytes(mp3_bytes, target_sr=target_sr)
                return audio, sr, f"edge-tts:{voice}"
            except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
                logging.getLogger(__name__).debug("edge-tts synthesis failed, using fallback: %s", exc)

        return _offline_fallback_voice(text, sr=target_sr), target_sr, "offline-formant-fallback"
