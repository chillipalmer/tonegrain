# Capturing the first real training dataset

The aim of the first dataset is to answer one question cleanly: **does a linear profile get a real pickup measurably and audibly closer to a real microphone than a well-tuned EQ does?** Keep every variable you can fixed so the answer isn't muddied.

## 1. Scope: one instrument, one pickup

- Start with **one instrument and one pickup installation**. Don't mix instruments, pickups or pickup blends in the first dataset. A profile does not transfer across instruments, pickup installs or mic positions, and mixing them hides whether the method works at all.
- Use **one microphone in one position** for the whole session. Multi-mic blends and room-sound layers come later, as separate, optional profiles.
- Use new strings that have settled in for a day, and tune before every take.

## 2. Room and microphone placement: close mic, dead space

The filter learns everything that differs between the pickup and the mic signal, **including the room**. A room learned into a profile follows you to every venue and usually sounds wrong there.

- **Default:** a close microphone (about 15 to 30 cm) in the deadest space you have. A heavily furnished room, a vocal booth, or a corner treated with duvets or absorbent panels all work. A small, bare, reflective room is the worst case.
- A good starting position on a steel or nylon-string guitar is about 20 cm from the body, aimed where the neck meets the body (around the 12th to 14th fret). It should be on-axis, not aimed straight into the soundhole, which gives boomy, unrepresentative low end. Write down the distance, angle and target point exactly.
- Use a small-diaphragm condenser or another mic with a smooth, known on-axis response. Turn off any low-cut on the mic unless you plan to keep it for every capture.
- If you later want room character, capture it as a **separate profile** rather than letting it into the base profile.
- Keep yourself still relative to the mic. Mark the floor and the chair position. Movement changes the comb filtering between direct sound and reflections, and the model reads that as noise.

## 3. Interface and levels (48 kHz, 24-bit)

- Record **pickup and mic simultaneously on one interface**, so they share a clock. Never pair two separately clocked recorders.
- Set the session to **48 kHz, 24-bit**. Record to WAV, either two mono files or one two-channel file with the pickup on channel 1 and the mic on channel 2.
- **Passive piezo** pickups need a high-impedance input (1 MΩ or more, ideally a dedicated instrument input or a high-Z DI) or the low end is lost. Use the same input every time and write down which one it was.
- Set gains so the **loudest hits peak around -12 to -6 dBFS** on both channels. Do not let anything clip. Turn off all processing on the interface and in the recording software: no EQ, compression, limiting, automatic gain, low-cut, noise suppression or monitoring effects printed to the file.
- Note the preamp gain settings. Don't touch them between takes in a session, and if you must, start a new session.
- Check the pickup's battery or preamp, if it is active.

## 4. What to play

Record **separate takes**, each about 1 to 3 minutes long, plus about 5 seconds of silence at the start of each so the noise floor can be checked.

**Training takes** should total at least 4 to 6 minutes and cover:

- single notes across the whole range, open strings and up the neck;
- chords in several voicings and positions;
- soft and hard attacks; strumming with fingers and with a pick, if you use one;
- fingerpicking, harmonics, muted and palm-muted notes;
- anything idiomatic to how you play live (percussive slaps, for example).

**Held-out takes** (at least two, never used for training) should be **separate performances** of representative material. Use a song or two, at the dynamics you play on stage. Don't cut them from the training takes. Overlapping material makes the evaluation optimistic.

## 5. File layout and notes

```
data/raw/2026-12-xx_<instrument>_<pickup>/
    train_01.wav  train_02.wav  train_03.wav
    heldout_01.wav  heldout_02.wav
    session.md        # instrument, strings, pickup, input, preamp gains, mic, position, room, notes
```

Treat `data/raw/` as read-only. Everything generated goes in `data/derived/`.

## 6. Train and check

```bash
tonegrain train --stereo data/raw/<session>/train_01.wav --stereo data/raw/<session>/train_02.wav \
    --stereo data/raw/<session>/train_03.wav \
    --name "<instrument> <pickup>" --out data/derived/<session>/profile --stage-variant \
    --instrument "<instrument>" --pickup-type "<pickup>" --microphone "<mic>" \
    --position "20 cm, 14th fret, on-axis" --save-config data/derived/<session>/settings.json

tonegrain evaluate data/derived/<session>/profile.tgp.json \
    --stereo data/raw/<session>/heldout_01.wav --stereo data/raw/<session>/heldout_02.wav \
    --report data/derived/<session>/eval.json --audition-dir data/derived/<session>/audition
```

Read the training warnings. These are the important ones:

| Warning | Likely cause | Fix |
|---|---|---|
| clipping | gain too high | re-record lower |
| low level / small range above the quietest 5% | gain too low or noisy pickup | raise gain, check the cable or battery |
| dropouts | interface buffer under-runs | larger buffer, close other apps |
| weak alignment peak | files are not a simultaneous pair, or the wrong channel | check the channel mapping |
| polarity inverted | usual with some pickups or mics; corrected automatically | none needed, but write it down |
| weak pickup excitation near X Hz | material doesn't cover that range | play more notes or techniques there |
| low-coherence regions | room, movement, noise, or behaviour a fixed filter can't model | deader room, keep still, more takes |

Typical delays are 0.5 to 1.5 ms for a mic 20 to 50 cm away. A much larger figure suggests a routing or latency-compensation problem in the recording software.

## 7. Listen blind

`--audition-dir` writes clips A to D: the mic, the raw pickup, the fitted EQ and the model, all loudness-matched and in random order. A `ratings.csv` sheet comes with them. Rate naturalness, attack, body and harshness, rank your preference, and **only then** open `KEY_do_not_open_until_rated.json`. If you can, have someone else run the playback, and repeat with a different `--seed`.

## 8. Stage check (once a profile passes)

Before using a profile live, play it through a PA at gig volume and compare the studio and stage variants. Note the volume at which feedback starts with each. The stage variant should hold off longer. Treat this as a measured comparison, not an assumption.
