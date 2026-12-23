"""Spatial power spectra of video frames, used to measure texture (high-frequency) energy.

Frequencies are in cycles per pixel: 0 is the frame mean and 0.5 is the Nyquist limit.
Each frame's luma is mean-removed and Hann-windowed before the FFT, so frame edges do
not leak into the high frequencies. Power is summed into radial bins and kept per frame,
which lets any bin-aligned cutoff be applied later without the frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709
N_BINS = 64  # bins split [0, 0.5) evenly; one extra bin holds the corners above 0.5
DEFAULT_CUTOFF = 0.125  # wavelengths under 8 px: finer than one Wan VAE latent pixel


def to_luma(frames: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) RGB or (T, H, W) luma, uint8 or float in [0, 1] -> (T, H, W) float64 luma in [0, 1]."""
    x = np.asarray(frames)
    x = x.astype(np.float64) / 255.0 if x.dtype == np.uint8 else x.astype(np.float64)
    return x @ LUMA if x.ndim == 4 else x


@lru_cache(maxsize=8)
def _layout(h: int, w: int, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window = np.outer(np.hanning(h), np.hanning(w))
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    idx = np.minimum((r / 0.5 * n_bins).astype(np.int64), n_bins).ravel()
    counts = np.bincount(idx, minlength=n_bins + 1)
    return window, idx, counts


@dataclass
class Spectrum:
    """Power summed per radial bin. sums has shape (..., T, n_bins + 1)."""

    sums: np.ndarray
    counts: np.ndarray  # pixels per bin, (n_bins + 1,)

    @property
    def n_bins(self) -> int:
        return len(self.counts) - 1

    @property
    def edges(self) -> np.ndarray:
        """Lower edge of each bin; the last bin runs from 0.5 to the corner."""
        return np.arange(self.n_bins + 1) * 0.5 / self.n_bins

    def _bin(self, f: float) -> int:
        b = f / 0.5 * self.n_bins
        if f >= 0.5:
            return self.n_bins
        if abs(b - round(b)) > 1e-9:
            raise ValueError(f"cutoff {f} is not on a bin edge (multiples of {0.5 / self.n_bins})")
        return int(round(b))

    def band(self, lo: float, hi: float = np.inf) -> np.ndarray:
        """Per-frame energy with lo <= frequency < hi (hi=inf keeps the corners). Shape (..., T)."""
        b0 = self._bin(lo)
        b1 = self.n_bins + 1 if hi == np.inf else self._bin(hi)
        return self.sums[..., b0:b1].sum(axis=-1)

    def hf(self, cutoff: float = DEFAULT_CUTOFF) -> np.ndarray:
        """Mean over frames of the energy at or above cutoff. Shape (...)."""
        return self.band(cutoff).mean(axis=-1)

    def lf(self, cutoff: float = DEFAULT_CUTOFF) -> np.ndarray:
        """Mean over frames of the energy below cutoff (the frame mean is removed beforehand)."""
        return self.band(0.0, cutoff).mean(axis=-1)

    def rapsd(self) -> tuple[np.ndarray, np.ndarray]:
        """Radially averaged power spectral density, averaged over frames: (bin centres, power)."""
        centres = self.edges[: self.n_bins] + 0.25 / self.n_bins
        mean_power = self.sums[..., : self.n_bins] / self.counts[: self.n_bins]
        return centres, mean_power.mean(axis=-2)

    def save(self, path: str | Path, **extra) -> None:
        np.savez_compressed(path, spec_sums=self.sums, spec_counts=self.counts, **extra)

    @classmethod
    def load(cls, path: str | Path) -> Spectrum:
        with np.load(path) as f:
            return cls(f["spec_sums"], f["spec_counts"])

    @classmethod
    def stack(cls, spectra: list[Spectrum]) -> Spectrum:
        return cls(np.stack([s.sums for s in spectra]), spectra[0].counts)


def spectrum(frames: np.ndarray, n_bins: int = N_BINS) -> Spectrum:
    """Per-frame radial power of the luma of (T, H, W, 3) frames or (T, H, W) luma."""
    luma = to_luma(frames)
    t, h, w = luma.shape
    window, idx, counts = _layout(h, w, n_bins)
    sums = np.empty((t, n_bins + 1))
    for i, frame in enumerate(luma):  # one frame at a time keeps memory flat for 480x832 clips
        x = (frame - frame.mean()) * window
        power = np.abs(np.fft.fft2(x)) ** 2 / (h * w)
        sums[i] = np.bincount(idx, weights=power.ravel(), minlength=n_bins + 1)
    return Spectrum(sums, counts)


def log_hf_ratio(a: Spectrum, b: Spectrum, cutoff: float = DEFAULT_CUTOFF) -> float:
    """ln(HF energy of a / HF energy of b). Negative means a has less fine detail than b."""
    return float(np.log(a.hf(cutoff) / b.hf(cutoff)))


def rapsd_distance(gen: Spectrum, real: Spectrum, cutoff: float = DEFAULT_CUTOFF) -> dict[str, float]:
    """Mean log10 RAPSD difference over bins in [cutoff, 0.5).

    abs: mean |log10 P_gen - log10 P_real| (the plan's spectral distance)
    signed: mean (log10 P_gen - log10 P_real); negative = generated video lacks fine detail
    """
    f, pg = gen.rapsd()
    _, pr = real.rapsd()
    keep = f >= cutoff
    d = np.log10(pg[keep]) - np.log10(pr[keep])
    return {"abs": float(np.abs(d).mean()), "signed": float(d.mean())}


def texture_score(x_alpha: np.ndarray, x0: np.ndarray, cutoff: float = DEFAULT_CUTOFF,
                  eps: float = 1e-3) -> dict[str, float]:
    """How much an intervention changed texture rather than layout (plan section 4.2).

    r_band = E_band(x_alpha - x0) / E_band(x0), frame-averaged, and S = r_hf / (r_lf + eps).
    delta_hf = (E_hf(x_alpha) - E_hf(x0)) / E_hf(x0) gives the direction: > 0 adds fine detail.
    Frames must be the same clip made with the same prompt and seed.
    """
    l0, la = to_luma(x0), to_luma(x_alpha)
    s0, sa, sd = spectrum(l0), spectrum(la), spectrum(la - l0)
    r_hf = float(sd.hf(cutoff) / s0.hf(cutoff))
    r_lf = float(sd.lf(cutoff) / s0.lf(cutoff))
    return {"S": r_hf / (r_lf + eps), "r_hf": r_hf, "r_lf": r_lf,
            "delta_hf": float(sa.hf(cutoff) / s0.hf(cutoff) - 1.0)}
