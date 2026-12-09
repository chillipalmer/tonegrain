import numpy as np
import pytest
from scipy import signal

from tonegrain.align import apply_alignment, estimate_alignment
from tonegrain.estimate import EstimateSettings, SpectralAccumulator, design_response, estimate_transfer
from tonegrain.fir import FirSettings, design_fir, frequency_response_db
from tonegrain.synthetic import pink_noise

SR = 48000


def _estimate(pickup, mic, settings):
    al = estimate_alignment(pickup, mic, SR)
    acc = SpectralAccumulator(settings.nperseg, SR)
    acc.add(pickup, apply_alignment(mic, al), settings)
    return estimate_transfer(acc, settings), al


def test_recovers_known_fir_magnitude(known_fir_pairs):
    """With a known pickup->mic filter, the designed FIR matches it closely (SYNTHETIC)."""
    train, _ = known_fir_pairs
    s = EstimateSettings(smoothing_octaves=0.0)
    est, _ = _estimate(train.pickup, train.mic, s)
    h = design_fir(design_response(est, s), FirSettings(taps=8192)).h
    grid = np.geomspace(60, 15000, 400)
    _, t = signal.freqz(train.true_ir, worN=grid, fs=SR)
    err = frequency_response_db(h, grid, SR) - 20 * np.log10(np.abs(t))
    err -= np.median(err)  # overall gain is normalised separately
    # deep anti-resonance notches are filled in slightly (harmless, and limited by max_cut_db),
    # so judge the bulk of the response rather than the worst bin
    assert np.median(np.abs(err)) < 0.5
    assert np.percentile(np.abs(err), 90) < 1.5


def test_coherence_is_high_for_a_linear_path(known_fir_pairs):
    train, _ = known_fir_pairs
    est, _ = _estimate(train.pickup, train.mic, EstimateSettings())
    band = (est.freqs > 60) & (est.freqs < 15000)
    assert np.median(est.coherence[band]) > 0.98


def test_low_energy_bins_do_not_explode():
    """Pickup has no energy above 4 kHz; the filter must not boost noise there without bound."""
    n = 10 * SR
    src = pink_noise(3, n)
    sos = signal.butter(10, 4000, "lowpass", fs=SR, output="sos")
    pickup = signal.sosfilt(sos, src) + 1e-7 * np.random.default_rng(0).standard_normal(n)
    mic = src.copy()
    s = EstimateSettings()
    est, _ = _estimate(pickup, mic, s)
    resp = design_response(est, s)
    assert np.all(np.isfinite(resp.magnitude_db))
    assert np.max(resp.magnitude_db) <= resp.reference_db + s.max_boost_db + 1e-6
    h = design_fir(resp, FirSettings()).h
    assert np.all(np.isfinite(h))


def test_silence_and_dropouts_are_safe():
    n = 8 * SR
    x = pink_noise(4, n)
    x[2 * SR : 3 * SR] = 0.0  # a second of digital silence
    y = signal.lfilter([1, 0.5], [1], x)
    s = EstimateSettings()
    est, _ = _estimate(x, y, s)
    assert np.all(np.isfinite(est.h))
    h = design_fir(design_response(est, s), FirSettings()).h
    assert np.all(np.isfinite(h))


def test_all_silent_pickup_gives_finite_output():
    s = EstimateSettings()
    acc = SpectralAccumulator(s.nperseg, SR)
    acc.add(np.zeros(3 * SR), pink_noise(1, 3 * SR), s)
    est = estimate_transfer(acc, s)
    assert np.all(np.isfinite(est.h))


def test_stage_variant_caps_low_mid_boost(guitar_pairs):
    train, _ = guitar_pairs
    s = EstimateSettings()
    est, _ = _estimate(train.pickup, train.mic, s)
    studio = design_response(est, s, "studio")
    stage = design_response(est, s, "stage")
    band = (est.freqs >= 80) & (est.freqs <= 250)
    assert np.max(studio.magnitude_db[band]) > studio.reference_db + s.stage_max_boost_db + 1  # premise
    assert np.max(stage.magnitude_db[band]) <= stage.reference_db + s.stage_max_boost_db + 0.5
    hi = est.freqs > 1000  # outside the stage band the curve is untouched (bar light smoothing)
    assert np.median(np.abs(stage.magnitude_db[hi] - studio.magnitude_db[hi])) < 0.5


def test_settings_round_trip():
    s = EstimateSettings(max_boost_db=9.0, stage_band_hz=(90.0, 220.0))
    assert EstimateSettings.from_dict(s.to_dict()) == s


def test_low_coherence_bands_follow_the_energy_ratio_not_a_cut():
    """Real captures have low pickup/mic coherence in the treble (room, note-dependent radiation).

    The microphone still hears that energy, so the magnitude target must follow the
    energy ratio there rather than shrinking towards zero (which made a real profile
    duller than the raw pickup).
    """
    n = 12 * SR
    rng = np.random.default_rng(9)
    pickup = pink_noise(21, n)
    hp = signal.butter(4, 2000, "highpass", fs=SR, output="sos")
    incoherent = 2.0 * signal.sosfilt(hp, pink_noise(22, n))  # uncorrelated energy above 2 kHz
    mic = pickup + incoherent + 1e-6 * rng.standard_normal(n)
    s = EstimateSettings()
    acc = SpectralAccumulator(s.nperseg, SR)
    acc.add(pickup, mic, s)
    est = estimate_transfer(acc, s)
    resp = design_response(est, s)
    hi = (est.freqs > 4000) & (est.freqs < 12000)
    assert np.median(est.coherence[hi]) < 0.4  # premise: genuinely low coherence
    ratio_db = 10 * np.log10(np.median(est.syy[hi] / est.sxx[hi]))
    assert np.median(resp.magnitude_db[hi]) == pytest.approx(ratio_db, abs=1.5)
