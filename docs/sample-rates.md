# Sample rates: why 48 kHz capture loses nothing

Takes are recorded and trained at 48 kHz. Pedals that only accept 96 kHz (or
44.1 kHz) get the finished filter converted to their rate. This page shows that
this is transparent: an IR trained at 48 kHz and converted matches one trained
natively at 96 kHz to within a thousandth of a dB, far below what ordinary
playing variation changes, and far below audibility.

## The two conversions

1. **Audio resampling** (`audio.resample`): used when a recording is at another
   rate (`--resample`) and by the 96 kHz test below. Linear-phase polyphase in
   float64 with a Kaiser-windowed sinc: flat to 0.91 of the lower Nyquist
   (21.8 kHz at 48 kHz, 20.1 kHz at 44.1 kHz) and at least 180 dB down from
   the Nyquist itself, so nothing can fold back into the audio band. 24-bit
   audio has about 144 dB of range, so the residue is below anything a file can hold.
2. **IR rate conversion** (`fir.reshape_fir`): the finished filter is not
   resampled in time. Its exact complex response is computed on the new rate's
   design grid and a fresh minimum-phase FIR of the same duration is designed
   from it. Above the old Nyquist the band-edge gain is held. The training
   itself also holds the gain above 18 kHz (`fmax_hz`) at every rate, so the
   region above 20 kHz is treated the same however the take was recorded.

## Resampler, measured

Gain of a steady tone, and the worst leftover from a sweep of tones (aliases
when going down, images when going up), relative to the tone:

| conversion | gain at 20 kHz | gain at band edge | worst alias / image |
|---|---|---|---|
| 48 → 96 kHz, before | 0.0000 dB | −0.061 dB | −124 dB |
| 48 → 96 kHz, now | 0.0000 dB | 0.0000 dB | −188 dB |
| 96 → 48 kHz, before | 0.0000 dB | −0.061 dB | −67 dB (just above 24 kHz) |
| 96 → 48 kHz, now | 0.0000 dB | 0.0000 dB | −179 dB |
| 44.1 → 48 kHz, before | −0.032 dB | −0.061 dB | −125 dB |
| 44.1 → 48 kHz, now | 0.0000 dB | 0.0000 dB | −188 dB |

A widely used reference resampler at its very-high-quality setting measured
−176 to −185 dB with up to −0.006 dB at 20 kHz on the same test, so the new
filter is at least as good.

## IR conversion: a flaw found and fixed

The response used to be sampled on a fixed 32769-point grid and then
interpolated onto the (much finer) design grid. A long-ringing body resonance
is narrower than that grid, so its peak was smeared. On the recorded
cavaquinho takes the worst error was 0.08–0.15 dB near 47 Hz; on a synthetic
body with sharper modes it reached 1.4 dB at 129 Hz. The same path is used for
the stage voicing controls (strength, notch, low-cut) at 48 kHz, which had
the same, smaller, smear. The response is now computed directly on the design
grid (an FFT when the rates are whole multiples, chirp-z otherwise): worst
error 0.0003–0.0012 dB on the three recorded takes at 96, 44.1 and 48 kHz.

## Native 96 kHz training versus 48 kHz plus conversion

`tonegrain rate-proof` takes a high-rate pickup/mic pair and builds:

* **native**: trained at 96 kHz with the filter length and analysis window
  doubled, so it covers the same 341 ms and the same frequency resolution;
* **converted**: the same take resampled to 48 kHz, trained as usual, the
  filter converted to 96 kHz (what an IR export for a 96 kHz pedal does);
* **yardstick**: two native filters from the two halves of the training part.
  Their difference is what ordinary playing variation produces.

The first 60% trains, the last 40% is held out for scoring and the null test
(the pickup played through each filter, the difference measured within
20 Hz–20 kHz).

| | synthetic 96 kHz take | recorded take 01 (upsampled) |
|---|---|---|
| magnitude difference, RMS / worst | 0.0015 / 0.008 dB | 0.0001 / 0.0004 dB |
| phase difference, worst | 0.05° | 0.002° |
| null depth, native vs converted | −77 dB | −106 dB |
| null depth, yardstick halves | −21 dB | −12 dB |
| held-out score, native / converted | 8.985 / 8.984 dB | 4.790 / 4.790 dB |
| (before the fix) magnitude worst, null, score gap | 1.41 dB, −36 dB, 0.22 dB | |

The synthetic take is 90 s of a recorded pickup with added ultrasonic attack
noise (up to 48 kHz), played through a 140-mode body that extends to 40 kHz,
plus noise. The recorded take has no content above 24 kHz, so it only checks
the pipeline on a real instrument. A real 96 kHz take is the final check:

```
tonegrain rate-proof --pickup "96k - DI.wav" --mic "96k - Mic.wav" --out rate-proof --abx
```

This writes `rate-proof.json` and, with `--abx`, an ABX listening set from the
held-out part (A, B and eight X files that are each A or B, 24-bit dithered at
the take's rate; the key goes to `abx-key.json`).

## Conclusion

Recording at 48 kHz is kept as the default. A 96 kHz capture doubles file
sizes and training time and adds nothing the filter uses.
