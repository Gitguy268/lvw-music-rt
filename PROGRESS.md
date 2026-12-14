# Progress

Goal (2026-12-14): combine Magenta RealTime 3 (google/magenta-realtime-3, live accompaniment, CC-BY 4.0
weights) and LvW-Music-f4 (4-step ACE Music v1 Flash, full songs with vocals and lyrics). Train the small
model on this Mac (M4, 16 GB), store on SDrive, publish public on GitHub and Hugging Face.

## Decisions (user, 2026-12-14)

- Licence-clean route. The ACE Music licence (§5.3) forbids using ACE outputs (f4 songs included) to train
  any other model, so f4 audio is never training data. What is trained: a LoRA for Magenta RT 3 that
  accompanies a singer, learned from CC-BY / CC0 songs with vocals (Jamendo, split with Demucs). f4 joins at
  play time: f4 writes a song with vocals, Magenta RT 3 + the LoRA plays a live band to its vocal stem in
  Music-M.rs.
- Disk: deleted Music-M.rs/.cache/target (rebuildable) and ace-flash-turbo/merged (on HF). Scratch audio
  lives on the Mac and is deleted after tokenizing.

## Plan

1. Data. `tools/pick.py`: CC-BY (all versions) / CC0 Jamendo tracks from the JamendoMaxCaps metadata
   (Jamendo's vocal flag says "instrumental" for every row, so ranked by singer gender, lyric language and
   genre). Max 2 tracks per artist; 40 artists held out for the gate. `tools/stems.py` (htdemucs, MPS)
   keeps the 40 s window with the most singing (skip if < 60% of seconds have vocals).
   `tools/tokens.py`: SpectroStream tokens of vocals, drums+bass+other, and one more role per track
   (its input = mix without it), MusicCoCa style of the middle 10 s of the mix.
2. `train.py`: LoRA r32 on the 52 feed-forward layers (encoder, temporal and depth decoder; 16.4M params),
   bfloat16 base, MLX on the M4. Teacher-forced full-sequence pass (`tools/mrt.py decoder_logits`; the
   upstream `layer_with_emits` never ran in MLX). 128-frame windows (5.1 s), batch 2, 60% main task
   (vocals -> drums+bass+other), 40% the other role. Guidance tokens 1.0 (plain conditional; the base is
   guidance-distilled), condition dropout 0.15 like upstream, style 6 levels 70% / 12 levels 30%.
   1500 steps, AdamW 1e-4, warm-up 50, cosine to 1e-5. ~4 s/step, 7.7 GB.
3. `gate.py` (fixed before training, see below).
4. `merge.py` patches the feed-forward kernels of Google's checkpoint in place; `music-m convert` makes
   f16 / q8 / q4 for Music-M.rs; bench + score natively.
5. Publish: GitHub Gitguy268/lvw-music-rt (code Apache-2.0), HF Lucasgitguy-co/LvW-Music-RT (adapter +
   Music-M.rs weights, CC-BY 4.0 as an adaptation of Google's weights; data credits list).

## Gate (fixed 2026-12-14, before training)

Adapter against the unchanged model (same code, adapter zeroed), held-out artists only:
- G1 fit: teacher-forced cross-entropy of the real drums+bass+other given the vocals, role
  bass+drums+other, guidance tokens 1.0: adapter <= 0.90 x base. (A 30-step smoke adapter already gave
  -12%, so the bar was raised from 0.95 before the real run.)
- G2 accompany: 12 held-out vocals, 20 s each, recommended settings (guidance 1.4/0.6/3.6, temperature 1,
  top-k 30), style input MASKED: MusicCoCa similarity of the generated accompaniment to the real one,
  mean: adapter >= base. Changed before training (first draft gave the track's own style): the data's style
  is MusicCoCa of the mix, which describes the target and would give the answer away. The styled version is
  reported for 6 clips, not gated. For the same reason training masks the style 50% of the time on the main
  task (15% elsewhere).
- G3 no loss: text only, no input, 3 prompts x 10 s: MusicCoCa similarity to the prompt, mean:
  adapter >= base - 0.03.
PASS = G1 and G2 and G3. Publish either way, scores on the card.

## Checks done

- `tools/parity.py`: full-sequence logits = step logits (Google MLX fp32 golden, 80 frames incl. window
  wrap): max diff 1.4e-4, argmax 100%.
- `tools/selftest.py`: LoRA-wrapped bf16 model (adapter zero) vs golden: argmax 96%, loss 2.63.
- `train.py` resume tested; `merge.py` + `tools/check_merge.py`: merged fp32 logits = base + adapter
  within 6.6e-5 (adapter moved them by 22).

## Status

- 2026-12-14 afternoon: 1724 candidate rows, 1171 unique tracks downloaded, Demucs + tokens (logs/).
- 2026-12-14 evening: Demucs kept 314 of 1171 (27%; the rest had too little singing in the best 40 s):
  299 train, 15 held-out, all CC BY (CREDITS.csv, `tools/credits.py`). ~3.5 h of audio.
  A first training start with 92 tracks (run.sh did not wait) was killed and deleted. Real run: 1.56 s/step,
  7.8 GB, loss 5.24 at step 10 -> 4.37 at step 30.

- 2026-12-14 night: training done (1500 steps, loss 4.11, 1.66 s/step, 7.9 GB, ~42 min). First gate run
  (results/bad-scale/) measured G2/G3 on clipped audio: the upstream sampler returns int16-range values even
  with `int16_outputs=False`, and gate.py treated them as +-1 floats. G1 (teacher-forced) was unaffected:
  CE 5.151 -> 4.320 (-16%). Fix: divide by 32768 in `gate.generate`; checked with base text-only 10 s
  (prompt similarity 0.34 / 0.14 / 0.38 on its own prompt, highest of the three each time). Criteria unchanged;
  the whole gate was rerun.
- 2026-12-14 night: gate rerun (results/gate.json): G1 pass (5.151 -> 4.320), G2 pass (0.160 -> 0.198, 7/12),
  G3 FAIL (0.286 -> 0.235, bar 0.256). PASS = false. Not gated: styled G2 0.524 -> 0.287 (lower on all 6).
  The adapter accompanies better without a style and follows style/text worse. No retrain, no gate change:
  published as FAILED with scores (rule: publish finished models pass or fail).
- Merge: check_merge 6.8e-5. Calibrate on merged weights with held-out Jamendo vocals (548816). Converted
  f16/q8/q4 to model/ (SDrive). q4 smoke (seed 7): base 0.386/0.217/0.302 (= Music-M.rs card), RT q4
  0.112/0.129/0.230, RT f16 0.085/0.297/0.262. bench q4 34.7 ms/frame, RTF 0.87. play.py with f4: 25 s song
  -> band, ok. music-m with no --prompt masks the style, so docs recommend no prompt.
- Published 2026-12-14: github.com/Gitguy268/lvw-music-rt (public, CI green), huggingface.co/Lucasgitguy-co/LvW-Music-RT
  (public, 45 files, 9.7 GB, card says FAILED). Scratch mp3s, stems and merged checkpoint deleted; the model
  stays in model/ on SDrive, tokens in data/tok, adapters in ckpt/.
