import numpy as np
import pytest

from tonegrain.align import apply_alignment, estimate_alignment, fractional_shift
from tonegrain.synthetic import pink_noise

SR = 48000


@pytest.mark.parametrize("delay", [0.0, 3.25, 41.7, 300.5, -12.4])
@pytest.mark.parametrize("polarity", [1, -1])
def test_recovers_fractional_delay_and_polarity(delay, polarity):
    x = pink_noise(5, 4 * SR)
    y = polarity * fractional_shift(x, delay)
    al = estimate_alignment(x, y, SR)
    assert al.polarity == polarity
    assert al.delay_samples == pytest.approx(delay, abs=0.02)


def test_alignment_through_a_coloured_path(known_fir_pairs):
    train, _ = known_fir_pairs
    al = estimate_alignment(train.pickup, train.mic, SR)
    assert al.polarity == -1
    assert al.delay_samples == pytest.approx(41.7, abs=0.05)


def test_apply_alignment_undoes_delay_and_polarity():
    x = pink_noise(6, 2 * SR)
    y = -fractional_shift(x, 17.4)
    al = estimate_alignment(x, y, SR)
    back = apply_alignment(y, al)
    core = slice(2000, -2000)
    err = np.sqrt(np.mean((back[core] - x[core]) ** 2)) / np.sqrt(np.mean(x[core] ** 2))
    assert err < 1e-3


def test_fractional_shift_round_trip():
    x = pink_noise(7, SR)
    y = fractional_shift(fractional_shift(x, 7.3), -7.3)
    core = slice(1000, -1000)
    assert np.max(np.abs(y[core] - x[core])) < 1e-6 * np.max(np.abs(x)) * 1e3
