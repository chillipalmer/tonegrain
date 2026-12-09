# Evaluation and success criterion

## Principle

A profile is judged only on **held-out performances**: separate recordings that were not used in training. Random frames cut from the training takes aren't independent and give optimistic numbers. Every candidate is **loudness-matched** to the microphone (RMS above 20 Hz) before scoring, because louder tends to sound better.

## Candidates

| Candidate | What it is |
|---|---|
| `raw_pickup` | the unprocessed pickup |
| `eq_baseline` | a fitted 31-band graphic EQ trained on the same takes (see algorithm.md §6) |
| `model` | the profile's filter |

## Metrics

| Metric | Meaning | Better |
|---|---|---|
| `lsd_db` | **primary.** Frame-wise log-spectral distance in 1/6-octave bands from 50 Hz to 16 kHz, over frames within 50 dB of the loudest | lower |
| `ltas_error_db` | RMS dB difference of long-term average spectra (1/6-octave) | lower |
| `aligned_snr_db` | waveform match after delay, polarity and least-squares gain alignment. Sensitive to phase, so minimum-phase filters score lower here by design | higher |
| `transient_corr` | correlation of spectral-flux onset envelopes (attack structure) | higher |
| `peak_gain_db`, `noise_gain_db` | the filter's largest boost and white-noise gain (noise amplification) | lower is safer |
| `latency_ms` | algorithmic latency of the filter (not converter or buffer latency) | lower |

1/6-octave bands are finer than the 1/3-octave EQ, so the metric can see the resonances the model is meant to capture. They are also coarse enough to ignore noise between harmonics.

## Success criterion

A profile **passes** a held-out take when both of these hold:

1. `LSD(eq_baseline) − LSD(model) ≥ --min-improvement` (default **0.5 dB**), and
2. `LSD(raw_pickup) − LSD(model) > 0`.

`evaluate --strict` exits with status 1 if any take fails, so it can gate scripts.

The 0.5 dB margin is an **initial engineering hypothesis**, not a known perceptual threshold. The plan for calibrating it:

1. For each real session, run `evaluate --audition-dir` and do blind ratings (see the capture guide, step 7).
2. Track the LSD improvement against the blind preference for the model over the EQ.
3. Set the margin at the smallest LSD improvement that reliably comes with a blind preference for the model. If no LSD margin predicts preference, change the metric rather than trusting it.

Phase 7 (dynamic or neural models) is gated on the same test: it must beat the linear profile on held-out LSD and in blind preference.

## Synthetic results

These figures come from the built-in synthetic guitar (`tonegrain synth`, seed 1, 30 s train, 15 s held-out). **They are synthetic and do not predict real-instrument results.**

| | LSD dB | LTAS dB | onset r |
|---|---|---|---|
| raw pickup | 16.18 | 16.10 | 0.605 |
| fitted EQ | 8.76 | 8.72 | 0.748 |
| model (studio) | 1.34 | 0.99 | 0.873 |

On the synthetic data the stage variant gives up some accuracy (LSD 3.8) by design, and still clears the EQ baseline. With a known pickup-to-mic filter, the model reaches under 1 dB LSD on held-out data (see `tests/test_pipeline.py::test_known_fir_heldout_is_close`).

## First real-capture findings

These come from the first real paired takes: one instrument, one pickup, an untreated room, and two mic distances.

- Pickup/mic coherence was high only around 300 to 600 Hz (about 0.9) and low elsewhere: 0.3 to 0.5 at 1 to 2 kHz and 0.1 to 0.3 above 3 kHz. It did not change with analysis window length, so it is not a clock or reverb-tail artefact. The pickup and mic hear genuinely different things there.
- After the low-coherence magnitude fix, the model beat the raw pickup by about 4 dB LSD. It matched the long-term tone better than the fitted EQ (LTAS error 1.6 to 2.2 dB against 3.0 to 3.7 dB). On frame-wise LSD it was only 0.2 to 0.3 dB ahead, which is below the 0.5 dB pass margin.
- Frame-wise LSD of about 5 to 6 dB for both the EQ and the model is dominated by note-to-note variation that no fixed filter can follow.
- Coarser smoothing (1/12 to 1/3 octave) did not help.

## Not yet covered (Phase 2 and later)

- plots (spectra, coherence, IR) and repeatable experiment reports;
- splitting results by register, dynamics and technique;
- comparing least-squares FIR fitting and other regularisation schemes;
- stage tests: feedback threshold, headroom, switching noise, long-run stability.
