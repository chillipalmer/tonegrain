#!/usr/bin/env bash
# End-to-end demo on SYNTHETIC data. Results say nothing about real instruments.
set -euo pipefail
RAW=data/raw/synth
OUT=data/derived/synth
mkdir -p "$OUT"

tonegrain synth "$RAW" --seed 1 --duration 30
tonegrain train --take "$RAW/train_pickup.wav" "$RAW/train_mic.wav" \
    --name "Synthetic guitar" --out "$OUT/profile" --stage-variant \
    --instrument "synthetic guitar" --pickup-type "synthetic piezo" --microphone "ideal" \
    --save-config "$OUT/settings.json"
tonegrain info "$OUT/profile.tgp.json"
for p in profile profile.stage; do
  tonegrain evaluate "$OUT/$p.tgp.json" --take "$RAW/heldout_pickup.wav" "$RAW/heldout_mic.wav" \
      --report "$OUT/$p.eval.json" --audition-dir "$OUT/audition_$p"
done
tonegrain apply "$OUT/profile.tgp.json" "$RAW/heldout_pickup.wav" "$OUT/heldout_model.wav"
tonegrain export-ir "$OUT/profile.tgp.json" "$OUT/profile_ir.wav"
tonegrain bench "$OUT/profile.tgp.json" --seconds 2
