import json

import numpy as np
import pytest
import soundfile as sf

from tonegrain.audio import (OUTPUT_CEILING_DBFS, quality_report, read_channel, resample, write_wav)
from tonegrain.profile import Profile

SR = 48000


def test_write_never_hard_clips(tmp_path):
    x = 1.8 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
    gain = write_wav(tmp_path / "loud.wav", x, SR)
    y, sr = sf.read(tmp_path / "loud.wav")
    assert sf.info(tmp_path / "loud.wav").subtype == "PCM_24"
    assert gain < 0
    assert np.max(np.abs(y)) <= 10 ** (OUTPUT_CEILING_DBFS / 20) + 1e-6
    # shape preserved: a scaled sine, not a clipped one
    assert np.max(np.abs(y / np.max(np.abs(y)) - x / np.max(np.abs(x)))) < 1e-4


def test_pcm24_round_trip_is_transparent(tmp_path, rng):
    x = 0.1 * rng.standard_normal(SR)  # peaks well below the output ceiling
    assert write_wav(tmp_path / "a.wav", x, SR) == 0.0
    y = read_channel(tmp_path / "a.wav").data
    err_db = 20 * np.log10(np.sqrt(np.mean((y - x) ** 2)) + 1e-30)
    assert err_db < -135  # dithered 24-bit: ~ -141 dBFS error


def test_float_round_trip_exact_enough(tmp_path, rng):
    x = 0.3 * rng.standard_normal(SR)
    write_wav(tmp_path / "f.wav", x, SR, "FLOAT")
    assert np.max(np.abs(read_channel(tmp_path / "f.wav").data - x)) < 1e-7


def test_resampler_rejects_aliases():
    t = np.arange(2 * SR) / SR
    x = np.sin(2 * np.pi * 23000 * t)  # above 22.05 kHz Nyquist of 44.1 kHz
    y = resample(x, SR, 44100)
    assert 20 * np.log10(np.max(np.abs(y[2000:-2000])) + 1e-30) < -100


def test_quality_report_flags_clipping_and_dropouts():
    x = 0.5 * np.sin(2 * np.pi * 100 * np.arange(2 * SR) / SR)
    x[1000:1010] = 1.0
    x[SR : SR + 200] = 0.0
    q = quality_report(x, SR, "test")
    assert q.clipped_samples >= 10
    assert q.dropouts == 1
    assert len(q.warnings) >= 2


def _profile(rng):
    return Profile(name="t", sample_rate=SR, h=rng.standard_normal(512), phase="minimum", latency_samples=0.0,
                   baseline_h=rng.standard_normal(512), metadata={"instrument": "test"})


def test_profile_round_trip_is_lossless(tmp_path, rng):
    p = _profile(rng)
    path = p.save(tmp_path / "p")
    assert path.name.endswith(".tgp.json")
    q = Profile.load(path)
    assert np.array_equal(p.h, q.h) and np.array_equal(p.baseline_h, q.baseline_h)
    assert q.metadata == p.metadata


def test_corrupt_profile_is_rejected(tmp_path, rng):
    path = _profile(rng).save(tmp_path / "p")
    d = json.loads(path.read_text())
    d["filter"]["data"] = d["filter"]["data"][:-8] + "AAAAAAA="
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="checksum"):
        Profile.load(path)


def test_newer_schema_is_rejected(tmp_path, rng):
    path = _profile(rng).save(tmp_path / "p")
    d = json.loads(path.read_text())
    d["schema_version"] = 999
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="newer"):
        Profile.load(path)
