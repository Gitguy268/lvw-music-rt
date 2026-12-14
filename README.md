<div align="center">

# LvW-Music-RT

A LoRA that teaches Google's Magenta RealTime 3 to play a live band behind a singer. Trained on a MacBook Air M4, and it runs live in Music-M.rs.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Music-RT) · [Results](#results) · [Install](#install) · [Use it](#use-it) · [Train it yourself](#train-it-yourself)

![License](https://img.shields.io/badge/code-Apache--2.0-blue) ![Weights](https://img.shields.io/badge/weights-CC%20BY%204.0-lightgrey) ![Gate](https://img.shields.io/badge/release%20gate-failed-red) ![Speed](https://img.shields.io/badge/q4%20on%20M4-RTF%200.87-informational)

</div>

[Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3) (2.3B, Google) streams music 40 ms at a time and can accompany an input track, but it was trained mostly on instrumental music. [LvW-Music-f4](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4) writes whole songs with vocals and lyrics. This project puts the two together. I trained a LoRA so that Magenta RT 3 plays drums, bass and the other parts to a vocal track. Then `play.py` has f4 write a song, splits off its vocals and has Magenta RT 3 play a new band to them.

f4's songs are only played to. None of its output was used to train, calibrate or test this model; the ACE Music licence does not allow that. The training data is 314 Creative Commons BY songs from Jamendo, split into stems with Demucs ([CREDITS.csv](CREDITS.csv)).

Not affiliated with or endorsed by Google, ACE Music or Jamendo.

## Results

The release gate was written down before training ([PROGRESS.md](PROGRESS.md)). The model passes two of its three checks and fails the third, so the release is marked failed. All scores compare the adapter with the same model with the adapter switched off, on 15 songs by artists held out of training.

| Check | Base | LvW-Music-RT | Pass mark | Result |
| --- | ---: | ---: | --- | --- |
| G1 fit: cross-entropy of the real band given the vocals | 5.151 | 4.320 (−16%) | ≤ 90% of base | pass |
| G2 accompany: MusicCoCa similarity of the generated band to the real one, no style given, 12 clips of 20 s | 0.160 | 0.198 | ≥ base | pass (7 of 12 clips better) |
| G3 text only: MusicCoCa similarity of 10 s to its prompt, 3 prompts | 0.286 | 0.235 | ≥ base − 0.03 | fail |

The adapter learned to follow a singer, but it follows a style worse. Given no style it plays closer to the real band (G2). Given the song's own style it scores 0.287 against 0.524 for the base, lower on all 6 clips I tried (reported, not gated). With text alone it follows the prompt less well (G3). So use it without a prompt when it accompanies a singer, and use the base model when you want to steer the style.

<details>
<summary>The weights in Music-M.rs (q4, q8, f16)</summary>

Not part of the gate. Same prompts and seed 7 as the [Music-M.rs](https://huggingface.co/Lucasgitguy-co/Music-M.rs) card; the base numbers below match that card exactly.

| Prompt | Base q4 | LvW-Music-RT q4 | LvW-Music-RT f16 |
| --- | ---: | ---: | ---: |
| funky bass and drums | 0.386 | 0.112 | 0.085 |
| ambient piano | 0.217 | 0.129 | 0.297 |
| heavy metal guitar | 0.302 | 0.230 | 0.262 |

Speed is unchanged, since the adapter is merged into the same layers: q4 runs at 34.7 ms per 40 ms frame end to end on the M4 (RTF 0.87), so it plays live. Accompanying two more held-out vocal clips, the q4 output had no clipped samples (−25 and −29 dBFS).

</details>

<details>
<summary>Training</summary>

I picked 1171 CC BY and CC0 Jamendo songs from the JamendoMaxCaps metadata, at most 2 per artist, with 40 artists held out. Demucs (htdemucs) found enough singing in 314 of them, about 3.5 hours: 299 for training and 15 held out. Each song gives 40 s of SpectroStream tokens for the vocals, for drums+bass+other, and for one other part.

The LoRA has rank 32 on the 52 feed-forward layers of the encoder and both decoders (16.4M parameters). The model learns from full sequences at once, which the upstream MLX code could not do (`tools/mrt.py` adds it; its logits match the step-by-step model within 1.5e-4). Each window is 5.1 s, and 60% of them ask for drums+bass+other from the vocals. The style input is masked half the time on that task. Training ran 1500 steps at batch 2 with AdamW at 1e-4 and took 42 minutes on the M4 at 7.9 GB.

`merge.py` adds the adapter to the feed-forward kernels of Google's checkpoint and checks that nothing else changed; the merged model matches base plus adapter within 7e-5. Then `music-m convert` writes the three formats, and the q4 rounding uses importance measured on a held-out Jamendo vocal.

</details>

<details>
<summary>Tested / Not tested</summary>

| Tested | How |
| --- | --- |
| Full-sequence training pass | logits vs Google's MLX step logits, 80 frames: within 1.5e-4, same argmax on all |
| Merge | merged fp32 checkpoint vs base + adapter: within 6.8e-5 |
| Gate | `gate.py` on 15 held-out songs (table above) |
| q4 / q8 / f16 in Music-M.rs | `music-m generate`, `score`, `bench` on the M4 |
| `play.py` with f4 | caption + lyrics → 25 s song → vocals → band, on the M4 |

| Not tested | Why |
| --- | --- |
| Live mode (`music-m serve`) and the browser build | same files and code as Music-M.rs, but I did not run them with these weights |
| Listening tests | the scores are MusicCoCa similarities, not human ratings |
| Other machines | only a MacBook Air M4 with 16 GB |

</details>

## Install

Install [Music-M.rs](https://github.com/Gitguy268/Music-M.rs) and download the weights:

```sh
cargo install --git https://github.com/Gitguy268/Music-M.rs music-m
hf download Lucasgitguy-co/LvW-Music-RT --include "q4/*" "spectrostream/*" "musiccoca/*" "config.json" --local-dir LvW-Music-RT
```

For `play.py` you also need Python with Demucs (`pip install demucs`) and ffmpeg. To have f4 write the song, install ACE Music v1 Flash and LvW-Music-f4 as the [LvW-Music-f4 README](https://github.com/Gitguy268/lvw-music-f4) describes.

## Use it

Play a band to a vocal track (leave out `--prompt`, see Results):

```sh
music-m generate --model LvW-Music-RT --input-audio vocals.wav --role bass+drums+other --mix -o band.wav
```

From a whole song, or from a caption and lyrics with f4:

```sh
python play.py --song song.wav --out band.wav
python play.py --caption "indie folk, warm female vocal" --lyrics lyrics.txt \
  --ace-home path/to/ace-flash-turbo --ace-python path/to/ace/python \
  --f4-adapter adapter-01000.safetensors --out band.wav
```

`play.py` splits the vocals off with Demucs and runs `music-m generate` on them. `--role` picks the parts (`bass`, `drums`, `other` or a combination).

## Train it yourself

Needs an Apple silicon Mac with 16 GB, Google's Magenta RT 3 MLX package and checkpoint (as in Music-M.rs, with `MAGENTA_HOME` set to the folder of the Google download), about 10 GB free on the Mac for downloads and stems, and about 6 hours.

```sh
cat jamendomaxcaps/*.jsonl > meta.jsonl   # metadata rows of amaai-lab/JamendoMaxCaps
python tools/pick.py meta.jsonl 1200 > data/candidates.jsonl
mkdir -p mp3 stems && python -c "import json; [print(json.loads(l)['id'], json.loads(l)['audiodownload']) for l in open('data/candidates.jsonl')]" |
  while read id url; do curl -sL "$url" -o mp3/$id.mp3; done && touch mp3/ALL_DONE
python tools/stems.py mp3 stems && touch stems/ALL_DONE      # Python with Demucs
python tools/tokens.py stems data/candidates.jsonl data/tok  # Python with Magenta RT
python train.py --steps 1500
python gate.py ckpt/adapter-01500.safetensors
python merge.py ckpt/adapter-01500.safetensors merged
music-m calibrate --from merged --audio heldout-vocals.wav --out imatrix.safetensors
music-m convert --from merged --to model --format 'q4,dep=q8,embed=q8' --name q4 --imatrix imatrix.safetensors
python tools/credits.py
```

| File | What it does |
| --- | --- |
| `tools/mrt.py` | Builds Google's MLX sampler; full-sequence decoder pass |
| `tools/lora.py` | The LoRA, conditioning frames and the loss |
| `train.py` | Trains the adapter (MLX), resumes from `ckpt/last` |
| `gate.py` | G1, G2 and G3 on held-out songs |
| `merge.py` | Adds the adapter to Google's checkpoint |
| `play.py` | Song (or f4) → vocals → band |
| `tools/parity.py`, `selftest.py`, `check_merge.py`, `test_merge.py` | The checks above |

## Licence

The code is Apache-2.0 ([LICENSE](LICENSE)). The weights on Hugging Face are an adaptation of Google's Magenta RealTime 3 weights and are CC BY 4.0, with Google's terms of use. The training songs are CC BY; their credits are in [CREDITS.csv](CREDITS.csv). See [NOTICE](NOTICE).
