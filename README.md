# ToneGrain

ToneGrain learns how an acoustic instrument's pickup signal differs from a microphone recording of the same instrument. It turns that difference into a filter (a "profile") that makes the pickup sound more like the miked instrument. The goal is to run profiles live through a stage DI, and later in a studio plugin.

**Status: Phase 1, offline research prototype.** It covers paired-WAV training, alignment, regularised FIR estimation, offline rendering, IR export, evaluation against a fitted-EQ baseline, and a synthetic test suite. There is a minimal desktop app for making pedal IRs, but no real-time engine, no hardware support and no neural modelling yet.

> All results produced by the test suite and the `synth` command are **synthetic**. They show that the maths works (a known filter, delay and polarity are recovered, and silent bands are handled safely). They say nothing yet about how convincing a profile sounds on a real instrument. That needs real captures, held-out evaluation and blind listening. See [docs/limitations.md](docs/limitations.md).

## Install

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest            # about 15 s; no instrument or recordings needed
```

Runtime dependencies are NumPy, SciPy and soundfile. They're pinned loosely in `pyproject.toml`, and soundfile bundles its own audio I/O library on most platforms.

## Audio standard

- **48 kHz, 24-bit PCM** for captures and rendered audio. Other rates and bit depths are read, but you get a warning. Rates are converted only when you ask for it (`--resample RATE`), using a long Kaiser-windowed polyphase filter with about 120 dB stop-band.
- All processing is float64. Profile filters are stored losslessly as float64.
- Output is never hard-clipped. Before 24-bit output, a signal that would peak above -0.3 dBFS gets a clean gain reduction, which is reported. It is then TPDF-dithered. Use `--format float32` for undithered float output.
- Supported input formats are WAV, FLAC and AIFF, in mono or multichannel. Pick channels with `--pickup-channel` and `--mic-channel`.

## Quick start (synthetic)

```bash
tonegrain synth data/raw/synth                       # deterministic SYNTHETIC train + held-out pairs
tonegrain train --take data/raw/synth/train_pickup.wav data/raw/synth/train_mic.wav \
    --name "Synthetic guitar" --out data/derived/synth --stage-variant \
    --instrument "synthetic" --save-config data/derived/synth.settings.json
tonegrain evaluate data/derived/synth.tgp.json \
    --take data/raw/synth/heldout_pickup.wav data/raw/synth/heldout_mic.wav \
    --report data/derived/synth.eval.json --audition-dir data/derived/audition
tonegrain apply data/derived/synth.tgp.json data/raw/synth/heldout_pickup.wav data/derived/heldout_model.wav
tonegrain export-ir data/derived/synth.tgp.json data/derived/synth_ir.wav
```

Or run `examples/synthetic_demo.sh`.

## Commands

| Command | What it does |
|---|---|
| `make-irs` | One step for live use: give it a pickup WAV and a mic WAV from the same take and it writes studio and stage IRs for a hardware IR loader with user IRs (WAV, 24-bit, 48 kHz; 200 ms = 9600 samples by default, any length with `--taps`), a notes file with any make-up gain, and a held-out quality check. `--check-take PICKUP MIC` also scores the written IRs on another take they were not trained on. `--strength PCT` sets how much of the learned correction to use (100 = as learned). `--stage-notch [HZ]` adds a narrow notch to the stage IR at the body resonance the IR boosts most (found automatically when no frequency is given), and `--stage-low-cut HZ` adds a low-cut to the stage IR only. Roles are guessed from names such as `07 - DI` / `07 - Mic` or `DI#07` / `Mic#07`. |
| `train` | Builds a profile from one or more paired takes (`--take PICKUP MIC` or `--stereo FILE`, both repeatable). `--stage-variant` also writes `NAME.stage.tgp.json`. `--save-config` and `--config` reproduce a run exactly. |
| `apply` | Renders a recording through a profile offline (`--method fft\|direct\|partitioned`, `--mix`, `--trim-db`, `--compensate-latency`, `--baseline`). |
| `export-ir` | Writes the filter as a WAV impulse response for existing convolution hardware or software (`--rate`, `--taps`, `--format`). It also writes a JSON sidecar with latency and any gain offset, and reports the error if you truncate. |
| `evaluate` | Scores a profile on held-out pairs against the raw pickup and a fitted graphic EQ, then prints PASS or FAIL. `--audition-dir` writes randomised, loudness-matched blind A/B clips and a ratings sheet. |
| `synth` | Writes a deterministic synthetic dataset. |
| `bench` | Times direct, FFT and partitioned convolution for a profile. |
| `info` | Validates a profile (checksum and schema) and summarises it. |

`tonegrain <command> --help` lists every option.

## Mac app

The app records the take itself, so no recording software is needed:

Above the steps, the **instrument** panel sets the instrument type (a preset), its lowest note and how it is played (plucked, strummed, bowed, percussive). Choose the lowest note in the menu, or press **Play it** and play it a few times: the app briefly opens the inputs chosen on the Inputs step (without leaving it), listens on the pickup for 5 s, names the note (and how many cents off it is) and picks it in the menu. The lowest note sets every low-frequency limit (the filter's low end, the scored bands, the stage IR's capped region, the body-notch search and the suggested low-cut). The styles choose what the guided take asks for: chords and strumming for a guitar, long bowed notes and bow positions for a double bass or cello. For low instruments the panel also shows tips on pickup input impedance and room boom.

1. **Inputs.** The screen is a sound hole: write the instrument and microphone on the maker's label inside it (they name the take), and pick the inputs. A tip on the same screen covers keeping room reflections out of the mic (close placement, distance from hard surfaces, a cardioid mic). The inputs are picked under the jack and XLR plugs: which inputs carry the pickup (a high-impedance instrument input) and the mic. Both come from one input stream on one interface, so they share a clock and stay sample-locked. The interface is switched to 48 kHz; the app refuses to record through a hidden sample-rate conversion.
2. **Levels.** A twin-needle meter drawn as half a sound hole shows both inputs; its rosette is the scale, with the target zone inlaid in abalone. **Check levels** listens to 10 s of your loudest playing and tells you how many dB to turn each gain knob up or down (target: loud peaks around -9 dBFS, within -15 to -5). Nothing is normalised; the app only advises.
3. **Record.** A guided take of about a minute (or two): 5 s of silence for the noise floor, then soft and loud single notes, soft and loud chords, fingerpicking, picking by the bridge, then over the neck, muted notes and harmonics, and a bit of a song, following the capture guide. Meters stay live; clipping or dropped audio means the take is not used and you're asked to record again. While you play, the app tracks how settled each third-octave band of the filter is (it compares two interleaved halves of the take; a band counts as learned when they agree within 1 dB) and shows it in the rosette round the sound hole: one tile per band, from low at the lower left round to high at the lower right, each turning to abalone as it is learned. A thin outer ring shows the time through the take, and the pickup and mic meters are drawn as two strings. If some bands are still unsettled before the ring-out, it adds up to two short extra steps (15 s each, ending early once everything is learned) asking for the playing that feeds them: low notes, mid-neck notes, bright picking or crisp strums. Bands that still haven't settled are listed in the result and in `take.json`.
4. **Done.** The results screen shows how much closer to the mic the IR gets than the bare pickup, with the pickup, fitted EQ and IR scores side by side, the studio and stage IRs, and how to load them into a pedal. *Listen* stays live on the final filter so you can compare.

Each screen fits the window without scrolling. The frequency response has three views: *Difference from the mic* (the default: each sound minus the mic, so the mic is the flat 0 dB line and the rest show their gap at each frequency), *What each filter does* (the boost or cut each filter applies to the pickup) and *Average spectrum* (each sound's long-term average spectrum, loudness-matched to the mic). On the results, *Frequency response*, *Listen and compare* and *Using it live* (how to load the IRs, plus any notes about the take) take turns in the same space. The instrument panel shows on the Inputs and Levels steps. Click an earlier step's name (Inputs, Levels, Record) to go back to it, except while recording or making the IRs. **IR options…** at the bottom opens the options and the Save to folder over the page. On a short screen the whole page scales down slightly instead of scrolling.

**Listening while you record.** Choose a pair of outputs under *Headphones* and the app plays the pickup to them through a low-latency stream that is separate from the recording. During the take the filter is re-learned from the take so far every few seconds (in a separate process, with the same training as the IRs) and blended in as the frequency bands settle, so the pickup gradually turns into the filtered sound; afterwards you hear the final filter. The filter is level-matched to the pickup so the morph doesn't jump in volume. *Listen* switches between Pickup, Filtered and Mic with a short crossfade. Recording and listening share one duplex stream run by a small compiled engine (`native/tg_engine.c`, built by `mac/build_app.sh`): it copies the pickup and mic samples untouched into a lock-free buffer for the take and does the convolution and headphone mix itself, so Python is never on the audio deadline. It asks the driver for its smallest buffer and uses 16-sample blocks by default (about 3.6 ms in total on a fast interface); the Listen bar offers 32/64/128 too. Without the compiled engine the app falls back to doing the same in Python, where 64 samples is the reliable minimum. The delay is shown next to the switch. Mute the same inputs in the interface's own monitor mixer, and use closed headphones so the mic doesn't hear them. Monitoring never touches the recorded audio.

The raw recording is kept losslessly (32-bit float mono WAVs, straight from the driver: no gain change, dither or resampling) in `<name>/recording/`, and the IRs are then made automatically. **From files** still accepts DI and mic WAVs recorded elsewhere: drop the DI and mic files from one take into the window, pick the options (stage IR, low-cut, quack cut, air, quality check) and press **Make IRs**. The IRs, notes and full-length profiles go to `~/Documents/ToneGrain IRs/<name>/` (changeable). The audio work is the same code as the command line.

The quality check scores the exported 24-bit IR, not the internal filter, on 2 s slices held back from training; the alignment and filter come only from the rest of the take. When an earlier recorded take has the same instrument and microphone, the app also scores the new IRs on it. That take was never used for training, so it is the fairest score. Both checks also report how the IR scores if the loader's IR-length setting plays only its first 100 or 40 ms.

The **Library** tab lists every set of IRs in the Save to folder, grouped by instrument, with scores, notes and a star for the one on your pedal. Opening one shows its results and Listen and compare again. **Remake** re-exports a take with the current IR options as a new version in `<take>/versions/`, leaving the original IRs untouched.

The icon source is `mac/icon.svg`; `mac/ToneGrain.icns` is rendered from it.

Build it on the Mac that will run it (Python 3.10 or newer needed; nothing else to install by hand):

```bash
./mac/build_app.sh --install     # builds dist/ToneGrain.app and copies it to /Applications
```

Or run it without building: `pip install -e ".[app]" && tonegrain-app`.

### Loading the IRs into a hardware IR loader

- Import each WAV with the loader's **original** offset, so it doesn't trim or shift the start.
- Set the loader's IR length to the IR's length (200 ms by default). Shorter settings truncate the filter and lose low end.
- The app's **Pedal** menu lists common IR pedals. Picking one sets the sample rate (48 kHz, or 96 kHz for a pedal that only accepts that; the IR is then converted from the 48 kHz filter by an exact redesign, see docs/sample-rates.md) and offers only the lengths it can use, including exact 1024- and 2048-sample lengths for multi-effects units. **Other** keeps every length. For any other pedal, the **IR length** option offers 20, 40, 100, 200, 400 and 500 ms. Next to it, it shows the likely latency on a typical hardware loader. That figure is rough, because loaders differ; the IR itself adds under 0.1 ms. It also says what the length buys: on real takes, a cavaquinho scored the same from 20 to 500 ms, while a steel-string guitar lost about 0.25 dB at 100 ms and 0.6 to 1.0 dB at 40 ms. 400 and 500 ms are for big, low instruments; past 341 ms the full filter is trained at 32768 taps so there is something to cut from.
- IRs keep the trained level (processed as loud as the bypassed pickup). When a filter's first sample would exceed full scale, a treble all-pass (unity gain at every frequency, under 0.1 ms of extra delay above about 10 kHz) spreads it so it fits. Only if that is not enough are both IRs scaled down together, and the notes give the make-up gain.
- A 200 ms truncation of the default 16384-tap minimum-phase filter is measured against the full filter on every export; on real steel-string takes it scored within about 0.03 dB.

## Success criterion

"Convincing" needs a number. `evaluate` measures the **log-spectral distance (LSD)** between each candidate and the held-out microphone take, after loudness matching. It uses 1/6-octave bands from 50 Hz to 16 kHz over active frames. The three candidates are the raw pickup, a **fitted 31-band graphic EQ** (trained on the same takes) and the model.

A profile **passes** a held-out take when the model's LSD is at least `--min-improvement` dB (default 0.5) below the fitted EQ's and also below the raw pickup's. The 0.5 dB margin is a starting hypothesis. Calibrate it against blind listening results from the `--audition-dir` sets before trusting it. More detail is in [docs/evaluation.md](docs/evaluation.md).

## Defaults that matter for live use

- **Minimum-phase filters** by default, which adds no algorithmic latency. This fits the under-3 ms end-to-end goal. Linear-phase (`--phase linear`) adds (taps-1)/2 samples of delay and is for studio and offline use only. Measured-phase is experimental.
- **Stage variant.** It caps boost between 80 and 250 Hz at +3 dB over the reference level (both adjustable), because body resonances in that range are where stage feedback starts.
- **Boost limit** of +15 dB, plus coherence-aware regularisation, so the filter never chases noise in bands the pickup barely captures.
- **Normalisation.** Profiles are scaled so the processed signal is as loud as the unprocessed pickup, which makes switching profiles on stage safe.

## Voicing: quack cut and air

`apply`, `export-ir` and `evaluate` take two optional, independent taste controls on top of a profile:

- `--quack-cut [DB]` is a broad bell cut (about 1.6 octaves wide) of the nasal upper mids typical of under-saddle piezo pickups. A bare flag means 4 dB. `--quack-hz` moves the centre (default 1000 Hz). Small, high-tuned instruments may want it higher.
- `--air [DB]` is a gentle high shelf for the open top end a microphone hears and a piezo misses. A bare flag means 4 dB, and it reaches half its gain at `--air-hz` (default 8000 Hz).

Both are capped at 12 dB. The filter is redesigned in its own phase mode, so a minimum-phase profile stays live-safe. The settings are recorded in the export sidecar and the evaluation report. They move the sound away from a strict mic match on purpose, so expect the score to change either way.

```
tonegrain export-ir data/derived/take3.tgp.json data/derived/take3-voiced.wav --quack-cut 3 --air 4
```

## Repository layout

```
src/tonegrain/
  audio.py      I/O, 48 kHz / 24-bit standard, resampling, dither, capture-quality checks
  align.py      fractional bulk delay and polarity (GCC-PHAT + sub-sample refinement)
  estimate.py   Welch cross-spectra, regularised H = S_yx / (S_xx + lambda), coherence, smoothing, limits, stage cap
  fir.py        minimum / linear / measured-phase FIR design, length sweep, rate conversion
  voicing.py    optional quack-cut and air controls applied on top of a profile
  baseline.py   fitted 1/3-octave graphic-EQ baseline
  render.py     direct, FFT and uniformly partitioned convolution; benchmark
  metrics.py    LSD, long-term spectral error, aligned SNR, transient correlation, filter stats
  profile.py    versioned JSON profile format
  pipeline.py   train / apply / evaluate orchestration
  synthetic.py  deterministic synthetic pairs (SYNTHETIC ONLY)
  cli.py        command-line interface
tests/          pytest suite (synthetic, runs without an instrument)
docs/           algorithm, evaluation, capture guide, profile format, limitations
examples/       synthetic end-to-end demo
data/           (git-ignored) raw/ for untouched recordings, derived/ for everything generated
```

Raw recordings and derived artefacts never go in git. Keep `data/raw/` read-only and regenerate everything in `data/derived/` from it plus a saved settings file.

## Documentation

- [docs/capture-guide.md](docs/capture-guide.md): how to record the first real dataset
- [docs/algorithm.md](docs/algorithm.md): the signal chain and why each choice was made
- [docs/evaluation.md](docs/evaluation.md): metrics, success criterion, blind listening
- [docs/sample-rates.md](docs/sample-rates.md): why 48 kHz capture plus IR conversion loses nothing, and the `rate-proof` test
- [docs/profile-format.md](docs/profile-format.md): the `.tgp.json` schema
- [docs/limitations.md](docs/limitations.md): what a fixed filter cannot do, and open decisions

## Licence

Not yet chosen. The licensing model is still an open project decision.
