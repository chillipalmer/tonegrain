# Capturing the first real training dataset

The aim of the first dataset is to answer one question cleanly: **does a linear profile get a real pickup measurably and audibly closer to a real microphone than a well-tuned EQ does?** Keep every variable you can fixed so the answer isn't muddied.

## 1. Scope: one instrument, one pickup

- Start with **one instrument and one pickup installation**. Don't mix instruments, pickups or pickup blends in the first dataset. A profile does not transfer across instruments, pickup installs or mic positions, and mixing them hides whether the method works at all.
- Use **one microphone in one position** for the whole session. Multi-mic blends and room-sound layers come later, as separate, optional profiles.
- Use new strings that have settled in for a day, and tune before every take.

## 2. Room and microphone placement: close mic, dead space

The filter learns everything that differs between the pickup and the mic signal, **including the room**. A room learned into a profile follows you to every venue and usually sounds wrong there.

- **Default:** a close microphone (about 15 to 30 cm) in the deadest space you have. A heavily furnished room, a vocal booth, or a space walled in with duvets or absorbent panels all work (see the checklist below). A small, bare, reflective room is the worst case.
- A good starting position on a steel or nylon-string guitar is about 20 cm from the body, aimed where the neck meets the body (around the 12th to 14th fret). It should be on-axis, not aimed straight into the soundhole, which gives boomy, unrepresentative low end. Write down the distance, angle and target point exactly.
- Use a small-diaphragm condenser or another mic with a smooth, known on-axis response. Turn off any low-cut on the mic unless you plan to keep it for every capture.
- If you later want room character, capture it as a **separate profile** rather than letting it into the base profile.
- Keep yourself still relative to the mic. Mark the floor and the chair position. Movement changes the comb filtering between direct sound and reflections, and the model reads that as noise.

### Making a dead space in an untreated room

Most home rooms are untreated, and an untreated room is the biggest risk to a good profile. You can get most of the way with things you already own. The aim is to make the microphone hear the instrument far more than the room.

- [ ] **Mic close: 20 to 30 cm.** Every halving of distance roughly doubles the direct sound relative to the room. Closer than about 15 cm exaggerates whichever part of the body the mic is aimed at.
- [ ] **Absorb the early reflections behind and beside you.** Hang or prop duvets, a mattress stood on its side, or heavy blankets about 0.5 to 1 m behind and to both sides of where you sit. Playing in front of an open wardrobe full of clothes works well. Put something soft on the floor between you and the mic (a rug or folded duvet).
- [ ] **Treat the space behind the mic too.** Sound bounces off the wall the mic faces and comes straight back into it. A duvet over a clothes horse or a door behind the mic helps.
- [ ] **Keep away from walls and corners.** Sit at least 1 m from any wall, and never in a corner, where low frequencies build up the most. Don't sit exactly in the middle of the room either. About a third of the way in from a wall is a good starting point.
- [ ] **Expect trouble below about 300 Hz.** Room modes (low-frequency resonances set by the room's dimensions) are the hardest problem. Soft furnishings barely touch them, and they land right on the body-resonance range the profile is trying to learn. Closer miking and keeping away from walls and corners are the main defences.
- [ ] **Quiet the room.** Turn off fans, fridges and heaters you can hear, and close windows.

**Quick room test before a full session.** Record two short paired takes (about a minute each) of the same varied material. Record one at your planned mic position and one with the mic moved about 15 cm sideways. Then:

```bash
tonegrain train --stereo test_A.wav --name roomtest --out data/derived/roomtest/A
tonegrain evaluate data/derived/roomtest/A.tgp.json --stereo test_B.wav
```

- Check the training output for **low-coherence regions**, especially below 300 Hz. Wide low-coherence bands there mean the room is dominating.
- In the evaluate output, the model should still **beat the fitted EQ baseline** on the moved-mic take. A score that falls apart when the mic moves only 15 cm means the profile has learned the room and the exact mic position, not the instrument. Add more absorption or move the setup, then test again.

Beating the EQ on a take from the *same* position doesn't prove the room is fine, because the mic recording you're matching contains the same room. The moved-mic test is the one that shows it.

**The gold standard** is a few hours in a treated room, such as a hired rehearsal or recording room with acoustic treatment. If your home results stay poor after the steps above, one short session there for the first dataset will tell you quickly whether the method or the room is the limit.

### Small, high-tuned instruments

The mandolin, ukulele and other small-bodied instruments such as the cavaquinho have little or no string energy below about 150 to 300 Hz, although the body's air resonance can sit lower, around 200 Hz. The pickup, however, still picks up handling noise, knocks and rumble down there. On the first real capture, the pickup channel carried rumble below 160 Hz about 20 dB louder than anything the mic heard.

- Mic at **15 to 20 cm**. A small body radiates less, so the room is relatively louder at a given distance.
- For the room test, move the mic **8 to 10 cm** sideways rather than 15.
- High-pass the pickup at about **100 Hz** for monitoring and on stage. Check where the body resonance is first (the training output reports the profile's peak gain frequency) and keep the cut well below it. To build the cut into a profile, use `train --low-cut 100`.
- Hold the instrument the same way throughout. Strap or cradle it, because small bodies move more and handling noise goes straight into the pickup.

### Big, low instruments (double bass, cello, acoustic bass guitar)

These reach far below a guitar: a double bass's open E is 41 Hz, and 33 Hz with a low C extension. Tell the app the lowest note, by choosing it or pressing Play it and playing it (or pass `--lowest-note` to `make-irs`). The filter's low limit, the scored bands, the progress meter, the stage IR's capped region, the body-notch search and the suggested low-cut all follow it. A guitar keeps the numbers it always had.

- **Input impedance matters much more.** A passive piezo (no battery, no preamp) into an ordinary 1 MΩ instrument input loses its bottom octave. The IR can only boost it back along with hiss. Use a preamp between the pickup and the interface, or an input of about 10 MΩ. Pickups with their own preamp, and magnetic pickups, are fine.
- **The room's boom is the main risk.** Ordinary rooms have strong resonances between about 40 and 120 Hz, and the mic hears them as part of the instrument. Use an omni mic if you have one, because a cardioid close up adds its own bass boost (proximity effect). Put it 30 to 50 cm away, aimed at the body between the bridge and the f-hole. Keep the player out of the corners and well away from walls.
- **Bowed and plucked.** The bow and the finger drive the same bridge, so one IR should suit both. Tick both styles and the guided take asks for long bowed notes, bowing near the bridge and over the fingerboard, and short strokes, as well as plucked notes. Long bowed notes give steady, clean data. After a guided take that has both, the quality check also scores the shared IR on each technique's held-out playing. It compares that with an IR trained on that technique alone. If one technique comes out at least 0.3 dB closer with its own IR, that IR is written too (`<name> - bowed.wav` or `<name> - plucked.wav`), at the same level as the others so you can switch between them. The 0.3 dB threshold is a first guess; on synthetic takes with identical behaviour, a technique's own IR scored 0.2 to 0.3 dB better just from fitting less data more closely.
- A 200 ms IR resolves detail of about 5 Hz, so very narrow body resonances near the lowest notes come out slightly smoothed. That limit comes from the IR length, not from the training.

## 3. Interface and levels (48 kHz, 24-bit)

- Record **pickup and mic simultaneously on one interface**, so they share a clock. Never pair two separately clocked recorders.
- Set the session to **48 kHz, 24-bit**. Record to WAV, either two mono files or one two-channel file with the pickup on channel 1 and the mic on channel 2.
- **Passive piezo** pickups need a high-impedance input (1 MΩ or more, ideally a dedicated instrument input or a high-Z DI) or the low end is lost. On a double bass or cello, use about 10 MΩ or a preamp (see above). Use the same input every time and write down which one it was.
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
