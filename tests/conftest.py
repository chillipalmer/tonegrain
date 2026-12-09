"""Shared fixtures. Everything here is SYNTHETIC: no instrument or recordings needed."""

import numpy as np
import pytest

from tonegrain.audio import Signal
from tonegrain.pipeline import Take
from tonegrain.synthetic import make_pair

SR = 48000


def as_take(pair, name="synthetic"):
    return Take(Signal(pair.pickup, pair.sample_rate, f"{name}_pickup.wav"),
                Signal(pair.mic, pair.sample_rate, f"{name}_mic.wav"))


@pytest.fixture(scope="session")
def known_fir_pairs():
    return (make_pair(seed=11, duration_s=12.0, scenario="known_fir", delay_samples=41.7, polarity=-1),
            make_pair(seed=12, duration_s=8.0, scenario="known_fir", delay_samples=41.7, polarity=-1))


@pytest.fixture(scope="session")
def guitar_pairs():
    return (make_pair(seed=21, duration_s=14.0, scenario="guitar"),
            make_pair(seed=22, duration_s=8.0, scenario="guitar"))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
