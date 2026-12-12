# Algorithm

The signal chain, the defaults it uses, and why. Every setting below is saved in the profile (`training.settings`) and can be reproduced with `train --config`.

## 1. Load and check

- Inputs are read as float64. Mismatched sample rates are an error unless you pass `--resample RATE`. The resampler is linear-phase polyphase in float64: flat to 0.91 of the lower Nyquist (21.8 kHz at 48 kHz) and at least 180 dB down from the Nyquist itself. See [sample-rates.md](sample-rates.md).
- Each take is checked for clipping (samples at or above 0.999 FS), level against its quietest 5% of 50 ms frames, dropouts (runs of digital silence longer than 1 ms inside the take), and 1/3-octave bands where the pickup's excitation is more than 50 dB below its strongest band.

## 2. Alignment: bulk delay and polarity

The mic lags the pickup by the acoustic travel time (about 2.9 ms per metre). That delay is not tone, so it is removed before modelling and recorded in the profile.

- **Estimator:** Welch-averaged generalised cross-correlation with PHAT weighting, band-limited from 20 Hz to 0.45·fs. PHAT whitens the cross-spectrum, which gives a sharp peak even through a strongly resonant body path. Plain cross-correlation is available.
- **Integer search** within ±30 ms (`--max-delay-ms`). Then **sub-sample refinement**: the band-limited correlation is evaluated directly on progressively finer grids around the peak, which is accurate to about 0.01 samples on synthetic data.
- **Polarity** is the sign of the correlation peak. An inverted mic is corrected and flagged.
- The mic is advanced by the fractional delay using a frequency-domain linear phase with zero padding, so nothing wraps around.

The delay found is the delay of the dominant, whitened path. Any phase response left after removing it is treated as part of the tone (it matters for the `measured` phase mode).

## 3. Transfer-function estimate

Only **playing segments** are used. A segment counts as playing if the pickup is within 40 dB of its loud (90th-percentile) level (`activity_range_db`). Mic-only noise in pauses, such as stand bumps, rustle or room noise, would otherwise be read as tone. Alignment mutes non-playing passages for the same reason.

With X the pickup and Y the aligned mic, averaged spectra use 32768-sample Hann segments (0.68 s, 1.5 Hz resolution at 48 kHz) with 50% overlap, averaged over all segments of all takes:

    S_yx = E[Y·conj(X)],  S_xx = E[|X|²],  γ² = |S_yx|² / (S_xx·S_yy)
    H = S_yx / (S_xx + λ(f))
    λ(f) = λ_rel · mean(S_xx in band)  +  w_c · S_xx · (1 − γ²) / γ²

- The long segment matters. A segment shorter than the body's ring-out biases the estimate and lowers coherence exactly at the resonances you want to capture. The first prototype used 8192 samples and lost 5 to 7 dB at synthetic body modes.
- The **absolute floor** (`--reg`, default 1e-4, which is -40 dB) protects near-silent pickup bins.
- The **coherence term** shrinks the complex estimate where the mic is poorly explained by the pickup. Low coherence comes from noise, room, movement or behaviour a fixed filter can't follow. This shrunk estimate is used only for the measured phase.
- **Magnitude is not shrunk.** Where coherence is low the microphone still hears the energy, and a listener hears it as tone. It just isn't linearly predictable from the pickup. So the magnitude target is cross-faded in dB, by coherence (smoothed over 1/12 octave), between the fine linear estimate |S_yx| / (S_xx + floor) and the 1/12-octave energy ratio sqrt(S_yy / S_xx). The fade runs from fully fine at γ² ≥ 0.7 to fully energy ratio at γ² ≤ 0.3. In low-coherence bands the model therefore behaves like a well-fitted EQ instead of cutting. The energy ratio was first smoothed over 1/3 octave. On real takes that smeared a strong, narrow body resonance (a +15 dB peak) about a third of an octave downwards, leaving the output 3–8 dB too hot just below it. At 1/12 octave that leftover drops to under 1 dB, and held-out LSD improves on six of seven cross-take tests, with one 0.04 dB worse (mean 5.58 → 5.41 dB). The gain over the fitted EQ grows from 0.28 to 0.46 dB. Narrower smoothing (1/16, 1/24) scores about the same.
- Why this matters: on the first real capture, pickup/mic coherence was only 0.1 to 0.3 above 2 kHz. Shrinking the magnitude there cut the treble by 10 dB or more, and the profile scored worse than the raw pickup.

## 4. Shaping the target response

1. **Smoothing:** 1/48-octave in the power domain by default (`--smoothing`, 0 to disable). On real recordings some smoothing averages out note-to-note variation. On synthetic data it costs a little accuracy.
2. **Band limits:** below `--fmin` (40 Hz) and above `--fmax` (18 kHz) the gain at the band edge is held, never extrapolated.
3. **Reference level:** the power-mean gain weighted by pickup energy, from 40 Hz to 10 kHz. This is the gain the pickup's energy actually sees, so boost and cut limits are relative to the loudness-neutral level.
4. **Gain limits:** at most +15 dB boost (`--max-boost`) and -48 dB cut (`--max-cut`) relative to the reference. Boost is the risky direction (noise and feedback), so it is the tighter limit.
5. **Stage variant** (`--stage-variant`): boost between 80 and 250 Hz is capped at +3 dB over the reference (`--stage-max-boost`), with half-octave raised-cosine shoulders and light 1/24-octave smoothing to round the corners. Elsewhere the curve is unchanged.

## 5. FIR design

The target is interpolated onto a dense grid (at least 16× the filter length, and at least 65536 points) before design.

| Mode | How | Latency | Use |
|---|---|---|---|
| `minimum` (default) | real-cepstrum minimum phase, truncation with a half-Hann fade over the last 25% | ~0 samples | live, and the < 3 ms goal |
| `linear` | zero-phase magnitude, centred, Tukey(0.5) window, odd length | (taps − 1)/2 (42.7 ms at 4097 taps) | studio and offline only |
| `measured` | smoothed measured phase where coherence is high, minimum phase elsewhere, pre-delay to hold pre-ringing | `--pre-delay` (64 samples) | research comparison |

**Filter length is not latency.** A minimum-phase filter has essentially zero algorithmic delay at any length; length costs only compute and memory. The default is **16384 taps** (341 ms). On a steel-string guitar, held-out LSD over 8 tests was 4.43 dB at 2048 taps, 4.10 at 4096, 3.79 at 8192 and 3.77 at 16384. The body's low modes ring for a long time, and a short filter can't hold them. With the finer 1/48-octave smoothing it reached 3.73, and the lead over the fitted EQ grew from 0.53 to 0.90 dB. On the cavaquinho length barely matters (5.41 → 5.38), so the longer default is better or equal on both instruments tested. Many hardware IR loaders accept only 1024 to 4096 taps. For those, `export-ir --taps` truncates with a fade and reports the error. Every profile records a **length sweep** (128 to 16384 taps) with magnitude error and energy centroid, so the shortest acceptable length for a hardware target can be read off rather than guessed. On the synthetic guitar, 4096 taps fits within 0.8 dB RMS, while 1024 taps is about 3 dB RMS because a 21 ms filter can't hold a 100 Hz body mode.

**Normalisation:** by default the filter is scaled so the processed training pickup has the same RMS as the unprocessed pickup (`--normalisation pickup_rms`). That makes profile switching level-safe. The gain applied is recorded. `none` keeps the raw mic-to-pickup gain ratio, which depends on preamp settings.

**Rate conversion of a profile** (for `--rate` on export, or `--resample-profile`) does not resample the taps, because time-domain resampling of a minimum-phase filter clips the resampler's pre-ringing and loses top-end gain. Instead the filter's exact complex response is evaluated on the new rate's frequency grid and a fresh FIR of the same duration is designed from it in the same phase mode. The response is computed exactly on the design grid, so even narrow body resonances are preserved to within about 0.001 dB (see [sample-rates.md](sample-rates.md)).

**Voicing** (`--quack-cut`, `--air`) uses the same redesign path. The filter's response is evaluated on a dense grid. A zero-phase gain curve is added to the magnitude, and a new FIR of the same length and phase mode is designed from it:

- quack cut: `-A * exp(-0.5 * (log2(f / fc) / 0.68)^2)`, about half depth one octave either side of `fc`;
- air: `+A * 0.5 * (1 + tanh(log2(f / fc) / 0.5))`, half gain at `fc`, rising over about two octaves.

The two curves add independently. In `evaluate` the voicing is applied to the model only, so the fitted EQ stays a plain baseline.

## 6. Fitted EQ baseline

The comparison baseline is a 31-band, 1/3-octave graphic EQ (25 Hz to 20 kHz). Its gains are the mic-to-pickup band-energy ratios from the same training takes, limited to ±15 dB around their median. It is realised as a minimum-phase FIR that interpolates smoothly between band centres, and normalised the same way as the model. This is an idealised, well-tuned EQ. A real one would do slightly worse, so the comparison is conservative.

## 7. Rendering

`apply` convolves in float64 using one of three methods:

- `fft`: overlap-add FFT (fastest offline);
- `direct`: time-domain reference;
- `partitioned`: uniformly partitioned overlap-save with a frequency-domain delay line and power-of-two blocks. This is how a real-time engine processes audio, and it is kept as the reference for later ports.

All three agree to within 1e-10. `bench` reports their real-time factor. In the partitioned engine the block size, not the filter length, sets the buffering latency.

## Alternatives not yet compared

The brief also calls for least-squares FIR fitting (time-domain Wiener and LMS) and alternative regularisation schemes. They are Phase 2 items. They belong in the evaluation harness so they can be compared on the same held-out takes.
