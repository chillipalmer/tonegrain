# Profile format (`*.tgp.json`), schema version 1

A profile is one UTF-8 JSON document. It is self-contained, human-inspectable and validated on load.

```jsonc
{
  "format": "tonegrain.profile",         // fixed identifier
  "schema_version": 1,                   // integer; readers refuse newer versions
  "tonegrain_version": "0.1.0",
  "created_utc": "2026-12-09T03:54:27+00:00",
  "name": "Dreadnought piezo",
  "variant": "studio",                   // "studio" | "stage"
  "metadata": {                          // free-form strings; these keys are conventional
    "instrument": "...", "pickup": "...", "microphone": "...", "position": "...", "notes": "..."
  },
  "sample_rate": 48000,
  "filter": {
    "phase": "minimum",                  // "minimum" | "linear" | "measured"
    "taps": 16384,
    "latency_samples": 0.0,              // algorithmic latency
    "latency_ms": 0.0,
    "encoding": "base64-float64-le",     // lossless
    "length": 16384,
    "sha256": "...",                     // of the raw little-endian float64 bytes
    "data": "..."
  },
  "baseline_eq": {                       // optional: the fitted comparison EQ
    "type": "graphic_eq_1/3_octave",
    "centres_hz": [...], "gains_db": [...],
    "filter": { "phase": "minimum", "encoding": "...", "length": ..., "sha256": "...", "data": "..." }
  },
  "response": {                          // 256-point log-frequency summary, for display only
    "freqs_hz": [...], "magnitude_db": [...], "coherence": [...], "reference_db": 0.0
  },
  "training": {
    "settings": { ... },                 // complete TrainSettings; `train --config` reproduces the filter
    "takes": [ { "pickup": {"file", "channel", "sha256"}, "mic": {...},
                 "duration_s", "alignment": {...}, "quality": {...} } ],
    "warnings": [...],
    "design_notes": [...],
    "unreliable_regions_hz": [[lo, hi], ...],
    "normalisation": { "mode": "pickup_rms", "gain_applied_db": 0.0 },
    "filter_stats": { "peak_gain_db", "peak_gain_hz", "noise_gain_db" },
    "energy_centroid_ms": 0.0,
    "length_sweep": [ { "taps", "duration_ms", "magnitude_error_db", "latency_ms", "energy_centroid_ms" } ],
    "environment": { "tonegrain", "numpy", "scipy", "python" }
  }
}
```

## Rules

- Readers must check `format`, refuse a `schema_version` newer than they support, verify every `sha256`, and reject non-finite taps. `Profile.load` does all of this, and `tonegrain info` runs it.
- Takes are identified by file name and SHA-256 only, not by full path, so profiles stay portable and don't leak local directory names.
- Any change to the meaning of an existing field means a new `schema_version`. New optional fields can be added within a version.
- Taps are stored at the training sample rate. Rate conversion happens at load or export time and is explicit (see algorithm.md §5).

## WAV IR export

`export-ir` writes a mono WAV (24-bit PCM by default, or float32) and a `<file>.wav.json` sidecar with the rate, taps, phase, latency and `gain_offset_db`. If the IR's peak would exceed -0.3 dBFS in fixed point, it is scaled down cleanly (never clipped) and the offset is recorded. Add that much make-up gain in the host to restore the profile's level. IRs are not dithered.
