# Limitations, assumptions and open decisions

## What a fixed linear filter cannot do

A profile is one linear, time-invariant filter. It cannot:

- **recreate information the pickup never captured.** If an under-saddle pickup barely senses top-plate or air-cavity motion in some band, no filter can restore what isn't in the signal. Low coherence flags those bands, and the regularisation deliberately refuses to boost noise there;
- **model note-dependent radiation.** Each note excites the body and radiates differently, so one filter gives the average;
- **follow changing geometry.** Player movement, instrument angle and mic distance change the response;
- **model room acoustics** that change between rooms. Capture in a dead space and treat room sound as a separate, optional layer;
- **reproduce dynamic or non-linear behaviour** (for example pickup compression or level-dependent brightness). That is what the Phase 7 experiments are for, gated by measured improvement.

Expect "closer to the mic than a well-tuned EQ, on held-out playing", not "indistinguishable from the mic".

## Assumptions in this prototype

- The pickup and mic are recorded simultaneously on one clock. Clock drift between devices is not detected or corrected.
- Bulk delay is constant through a take.
- Training material covers the frequency range and techniques that will be played.
- The 48 kHz rate, 16384-tap default length (it can be truncated for hardware with a short IR limit), +15 dB boost limit, 80 to 250 Hz stage band, +3 dB stage cap and 0.5 dB pass margin are **initial engineering hypotheses** to validate on real captures, not fixed requirements.
- The < 3 ms end-to-end latency goal is for future hardware. Here, only the filter's algorithmic latency is reported. Converter and buffering latency must be measured on the target device.

## Synthetic vs real

The test suite and `tonegrain synth` use synthetic signals: plucked-string models through a synthetic body and pickup colouration. They prove that known filters, delays and polarities are recovered and that silent or weak bands are handled safely. They do **not** show that a profile sounds convincing. Only real captures, held-out evaluation and blind listening can show that.

## Open project decisions

- operating system targets, final UI framework, hardware platform, budget;
- exact supported instruments and pickup types;
- licensing model (no licence file has been added yet);
- legal review of prior art and freedom to operate before any commercial distribution. This does not block research work.
