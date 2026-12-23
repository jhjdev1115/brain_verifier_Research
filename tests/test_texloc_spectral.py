import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from texloc.spectral import Spectrum, log_hf_ratio, rapsd_distance, spectrum, texture_score

H, W = 64, 96


def sinusoid(f, t=3):
    x = np.arange(W)[None, None, :]
    phase = np.arange(t)[:, None, None]
    return np.broadcast_to(0.5 + 0.4 * np.sin(2 * np.pi * f * x + phase), (t, H, W)).copy()


def hf_share(frames, cutoff=0.125):
    s = spectrum(frames)
    return float(s.hf(cutoff) / (s.hf(cutoff) + s.lf(cutoff)))


def test_sinusoid_power_lands_in_its_frequency_bin():
    s = spectrum(sinusoid(0.25))
    f, p = s.rapsd()
    assert abs(f[np.argmax(p)] - 0.25) <= 0.5 / s.n_bins
    assert hf_share(sinusoid(0.25)) > 0.99
    assert hf_share(sinusoid(1 / 32)) < 0.01


def test_window_keeps_frame_edges_out_of_high_frequencies():
    ramp = np.broadcast_to(np.linspace(0, 1, W), (2, H, W)).copy()  # a hard wrap-around edge without the window
    assert hf_share(ramp) < 1e-3


def test_blur_removes_high_frequencies_and_noise_is_flat():
    rng = np.random.default_rng(0)
    noise = rng.random((8, 128, 128))
    blurred = gaussian_filter(noise, sigma=(0, 2, 2))
    assert spectrum(blurred).hf() / spectrum(noise).hf() < 0.01
    _, p = spectrum(noise).rapsd()
    assert p[4:].std() / p[4:].mean() < 0.15
    assert rapsd_distance(spectrum(blurred), spectrum(noise))["signed"] < -1
    assert log_hf_ratio(spectrum(blurred), spectrum(noise)) < -3


def test_rgb_uint8_and_float_luma_agree():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (2, H, W, 3), dtype=np.uint8)
    luma = rgb.astype(float) / 255 @ np.array([0.2126, 0.7152, 0.0722])
    np.testing.assert_allclose(spectrum(rgb).sums, spectrum(luma).sums)


def test_band_rejects_cutoffs_between_bin_edges_and_survives_save(tmp_path):
    s = spectrum(sinusoid(0.2))
    with pytest.raises(ValueError):
        s.hf(0.1)
    s.save(tmp_path / "s.npz")
    t = Spectrum.load(tmp_path / "s.npz")
    np.testing.assert_array_equal(t.sums, s.sums)
    assert float(t.hf(1 / 16)) == pytest.approx(float(s.hf(1 / 16)))
    assert Spectrum.stack([s, t]).hf().shape == (2,)


def test_texture_score_separates_texture_changes_from_layout_changes():
    rng = np.random.default_rng(2)
    y, x = np.mgrid[:H, :W]
    blob = np.exp(-((x - 40) ** 2 + (y - 32) ** 2) / 200.0)
    base = np.stack([0.3 + 0.4 * blob + 0.02 * gaussian_filter(rng.standard_normal((H, W)), 0.7)
                     for _ in range(3)])
    texture = base + 0.03 * rng.standard_normal(base.shape)  # fine detail added, layout untouched
    layout = np.stack([shift(f, (0, 6), mode="nearest") for f in base])  # same texture, blob moved
    s_tex, s_lay = texture_score(texture, base), texture_score(layout, base)
    assert s_tex["S"] > 10 * s_lay["S"]
    assert s_tex["delta_hf"] > 0
    smoothed = gaussian_filter(base, sigma=(0, 1, 1))
    assert texture_score(smoothed, base)["delta_hf"] < 0
