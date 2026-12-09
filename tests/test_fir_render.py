import numpy as np
import pytest

from tonegrain.estimate import DesignResponse
from tonegrain.fir import (FirSettings, design_fir, energy_centroid_samples, length_sweep,
                           reconstruction_error_db, resample_fir, frequency_response_db)
from tonegrain.render import convolve, partitioned_convolve

SR = 48000


def _resp():
    f = np.linspace(0, SR / 2, 16385)
    lf = np.log2(np.maximum(f, 1))
    mag = 8 * np.exp(-((lf - np.log2(110)) ** 2) / 0.05) - 6 * np.exp(-((lf - np.log2(3000)) ** 2) / 0.3)
    return DesignResponse(f, mag, np.zeros_like(f), np.ones_like(f), 0.0, "studio", SR)


def test_minimum_phase_has_no_algorithmic_latency():
    r = design_fir(_resp(), FirSettings(taps=2048, phase="minimum"))
    assert r.latency_samples == 0.0
    assert energy_centroid_samples(r.h) < 200
    assert reconstruction_error_db(r.h, _resp()) < 0.5


def test_linear_phase_is_symmetric_with_half_length_delay():
    r = design_fir(_resp(), FirSettings(taps=2048, phase="linear"))
    assert len(r.h) % 2 == 1
    assert np.allclose(r.h, r.h[::-1], atol=1e-12)
    assert r.latency_samples == (len(r.h) - 1) / 2


def test_measured_phase_latency_is_pre_delay():
    r = design_fir(_resp(), FirSettings(taps=2048, phase="measured", pre_delay=32))
    assert r.latency_samples == 32


def test_longer_filters_fit_better():
    errs = [row["magnitude_error_db"] for row in length_sweep(_resp(), FirSettings())]
    assert errs[-1] < errs[0]
    assert errs[-1] < 0.5


@pytest.mark.parametrize("block", [32, 64, 256])
def test_convolution_methods_agree(rng, block):
    x = rng.standard_normal(20000)
    h = rng.standard_normal(1500) * np.exp(-np.arange(1500) / 300)
    ref = np.convolve(x, h)[: len(x)]
    for y in (convolve(x, h, "fft"), convolve(x, h, "direct"), convolve(x, h, "partitioned", block)):
        assert np.max(np.abs(y - ref)) < 1e-10


def test_partitioned_matches_full_length(rng):
    x = rng.standard_normal(5000)
    h = rng.standard_normal(700)
    full = np.convolve(x, h)
    y = partitioned_convolve(np.concatenate((x, np.zeros(len(h) - 1))), h, 64)
    assert np.max(np.abs(y - full)) < 1e-10


@pytest.mark.parametrize("rate", [44100, 96000])
def test_resampled_fir_preserves_gain(rate):
    h = design_fir(_resp(), FirSettings(taps=4096)).h
    h2, lat = resample_fir(h, SR, rate)
    assert lat == 0.0
    grid = np.array([100.0, 110.0, 1000.0, 3000.0, 10000.0])
    diff = frequency_response_db(h2, grid, rate) - frequency_response_db(h, grid, SR)
    assert np.max(np.abs(diff)) < 0.1


def test_resampled_linear_phase_keeps_its_delay_in_time():
    h = design_fir(_resp(), FirSettings(taps=2049, phase="linear")).h
    h2, lat = resample_fir(h, SR, 96000, "linear", 1024)
    assert abs(lat / 96000 - 1024 / SR) < 2 / 96000
