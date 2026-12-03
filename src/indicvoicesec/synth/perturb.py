"""Acoustic & telephony perturbation engine (PSTN G.711 u-law, noise, speed, pitch, whisper, reverb)."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from indicvoicesec.models import PerturbationConfig
from indicvoicesec.synth.tts import _resample_poly


def add_noise_snr(audio: np.ndarray, snr_db: float, noise_type: str = "pink", seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(audio)
    if n == 0:
        return audio
    white = rng.standard_normal(n)
    if noise_type == "pink":
        # Voss-like 1/f spectral shaping
        freqs = np.fft.rfftfreq(n, d=1.0)
        scale = 1.0 / np.maximum(np.sqrt(freqs), 0.05)
        scale[0] = 0.0
        noise = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    elif noise_type == "babble":
        # Modulated multi-speaker mid-band babble proxy
        b, a = signal.butter(3, [0.04, 0.45], btype="bandpass")
        mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.7 * np.arange(n) / 16000.0)
        noise = signal.lfilter(b, a, white) * mod
    else:
        noise = white

    sig_pow = float(np.mean(audio.astype(np.float64) ** 2)) + 1e-12
    noise_pow = float(np.mean(noise**2)) + 1e-12
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    scaled = noise * np.sqrt(target_noise_pow / noise_pow)
    return np.clip(audio.astype(np.float64) + scaled, -1.0, 1.0).astype(np.float32)


def pstn_g711_ulaw(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulate real 8kHz PSTN telephony + ITU-T G.711 mu-law (mu=255) companding."""
    if len(audio) == 0:
        return audio
    # 300-3400 Hz telecom bandpass then downsample to 8 kHz
    sos = signal.butter(4, [300.0, min(3400.0, 0.48 * sr)], btype="bandpass", fs=sr, output="sos")
    bp = signal.sosfilt(sos, audio.astype(np.float64)).astype(np.float32)
    y8 = _resample_poly(bp, sr, 8000)

    # ITU-T G.711 mu-law compression -> 8-bit quantization -> expansion
    mu = 255.0
    x = np.clip(y8.astype(np.float64), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quant = np.round(comp * 127.0) / 127.0
    expanded = np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)

    return _resample_poly(expanded.astype(np.float32), 8000, sr)


def whisper_transform(audio: np.ndarray, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Transform speech toward whispered/hushed acoustics (attenuated F0 + aspirated noise)."""
    if len(audio) == 0:
        return audio
    rng = np.random.default_rng(seed)
    sos = signal.butter(3, 950.0, btype="highpass", fs=sr, output="sos")
    hp = signal.sosfilt(sos, audio.astype(np.float64))
    env = np.abs(signal.hilbert(hp))
    breath = rng.standard_normal(len(audio)) * env * 0.65
    out = 0.55 * hp + breath
    peak = max(float(np.max(np.abs(out))), 1e-6)
    return (0.32 * out / peak).astype(np.float32)


def room_reverb(audio: np.ndarray, sr: int = 16000, rt60: float = 0.45, seed: int = 0) -> np.ndarray:
    if len(audio) == 0:
        return audio
    rng = np.random.default_rng(seed)
    rir_len = max(int(rt60 * sr), 64)
    t = np.arange(rir_len) / sr
    rir = rng.standard_normal(rir_len) * np.exp(-6.9 * t / max(rt60, 0.05)) * 0.25
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir**2) + 1e-12)
    conv = signal.fftconvolve(audio.astype(np.float64), rir, mode="full")[: len(audio)]
    return np.clip(conv, -1.0, 1.0).astype(np.float32)


def apply_perturbation(audio: np.ndarray, sr: int, cfg: PerturbationConfig, seed: int = 0) -> np.ndarray:
    """Apply configured acoustic, codec, prosodic, and noise perturbations."""
    out = audio.astype(np.float32, copy=True)
    if len(out) == 0:
        return out

    if abs(cfg.speed_rate - 1.0) > 1e-3 and len(out) >= 2048:
        out = librosa.effects.time_stretch(out, rate=float(cfg.speed_rate)).astype(np.float32)
    if abs(cfg.pitch_steps) > 1e-3 and len(out) >= 2048:
        out = librosa.effects.pitch_shift(out, sr=sr, n_steps=float(cfg.pitch_steps)).astype(np.float32)
    if cfg.whisper:
        out = whisper_transform(out, sr=sr, seed=seed)
    if cfg.reverb_rt60 is not None and cfg.reverb_rt60 > 0:
        out = room_reverb(out, sr=sr, rt60=cfg.reverb_rt60, seed=seed)
    if cfg.pstn_ulaw_8khz:
        out = pstn_g711_ulaw(out, sr=sr)
    if cfg.snr_db is not None:
        out = add_noise_snr(out, snr_db=cfg.snr_db, noise_type=cfg.noise_type, seed=seed)
    return out
