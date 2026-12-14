"""Release gate: the adapter against the unchanged Magenta RT 3 (same code,
adapter set to zero), on held-out artists. Fixed before training:

G1 fit      teacher-forced cross-entropy of the real accompaniment
            (drums+bass+other) given the held-out singer's vocals, role
            bass+drums+other, guidance tokens 1.0: adapter <= 0.90 x base.
G2 accompany  generate 20 s of accompaniment for 12 held-out vocals at the
            recommended settings (guidance 1.4/0.6/3.6, temperature 1.0,
            top-k 30) with the style input MASKED, so only the singer steers:
            MusicCoCa similarity of the result to the real accompaniment,
            mean over clips: adapter >= base. (The data's style is the mix's
            own MusicCoCa, which would give the answer away.) The same with
            the style given is reported for the first 6 clips, not gated.
G3 no loss  text only, no input audio, 3 prompts x 10 s: MusicCoCa similarity
            to the prompt, mean: adapter >= base - 0.03.

python -I gate.py ckpt/adapter-01500.safetensors [--clips 12]
Writes results/gate.json and the generated WAVs to results/listen/."""
import os
import argparse
import json
import pathlib
import sys
import time
import wave

import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools'))
from magenta_rt import paths, musiccoca, audio as mrt_audio  # noqa: E402

paths.set_magenta_home(os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3'))
import lora  # noqa: E402

PROMPTS = ['funky bass and drums', 'ambient piano', 'heavy metal guitar']


def held_out():
  cand = {json.loads(l)['id']: json.loads(l)['split'] for l in open(ROOT / 'data/candidates.jsonl')}
  return [p for p in sorted((ROOT / 'data/tok').glob('*.npz')) if cand.get(p.stem) == 'heldout']


def set_adapter(loras, on, saved):
  for (p, m) in loras:
    m.lora_b = saved[p] if on else mx.zeros_like(saved[p])


def fit(exp, net, files, t=128):
  tot, n = 0.0, 0
  for p in files:
    z = np.load(p)
    style = list(z['style'].tolist())
    style[6:] = [-1] * 6
    for s in range(0, len(z['dbo']) - t + 1, t):
      fr = lora.frames_for(exp, style, z['v'][s:s + t, :8], lora.MAIN_ROLE, lora.TRAIN_SCALES)
      tg = lora.to_targets(z['dbo'][s:s + t])
      loss = lora.loss_fn(net, mx.array(fr[None]), mx.array(tg[None]))
      tot += loss.item()
      n += 1
  return tot / n


def generate(exp, sampler, frames, seed):
  mx.random.seed(seed)
  consts = {'temperature': mx.array([1.0]), 'top_k': mx.array([30])}
  spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)
  state = sampler.get_initial_state(1, spec, training=False, constants=consts)
  out = []
  for row in frames:
    seq = sl.Sequence(mx.array(row[None, None].astype(np.int32)), mx.array([[True]]))
    y, state = sampler.step(seq, state, training=False, constants=consts)
    mx.eval(y.values)
    out.append(np.array(y.values.astype(mx.float32))[0])
  # the sampler returns int16-range values even with int16_outputs=False
  return np.concatenate(out, 0).reshape(-1, 2) / 32768.0


def save_wav(path, x):
  x = np.clip(x, -1, 1)
  with wave.open(str(path), 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(48000)
    w.writeframes((x * 32767).astype('<i2').tobytes())


def cos(a, b):
  a, b = np.ravel(a), np.ravel(b)
  return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('adapter')
  ap.add_argument('--clips', type=int, default=12)
  ap.add_argument('--seconds', type=float, default=20)
  a = ap.parse_args()
  listen = ROOT / 'results/listen'
  listen.mkdir(parents=True, exist_ok=True)
  exp, net, loras, sampler = lora.build()
  lora.load_adapter(loras, a.adapter)
  saved = {p: m.lora_b for p, m in loras}
  coca = musiccoca.MusicCoCa()
  emb = lambda x: coca.embed(mrt_audio.Waveform(x.astype(np.float32), 48000))
  files = held_out()
  res = {'adapter': a.adapter, 'heldout_tracks': len(files)}
  t0 = time.time()

  for name, on in (('base', False), ('adapter', True)):
    set_adapter(loras, on, saved)
    res[f'g1_ce_{name}'] = fit(exp, net, files)
    print(name, 'G1 CE', res[f'g1_ce_{name}'], round(time.time() - t0), 's', flush=True)

  nf = int(a.seconds * 25)
  g2 = {'base': [], 'adapter': []}
  for i, p in enumerate(files[:a.clips]):
    z = np.load(p)
    style = list(z['style'].tolist())
    style[6:] = [-1] * 6
    s0 = (len(z['v']) - nf) // 2
    ref = emb(z['dbo_wav'][s0 * 1920:(s0 + nf) * 1920].astype(np.float32))
    voc = z['vocals'][s0 * 1920:(s0 + nf) * 1920].astype(np.float32)
    runs = [('', [-1] * 12)] + ([('styled_', style)] if i < 6 else [])
    for tag, st in runs:
      frames = lora.frames_for(exp, st, z['v'][s0:s0 + nf, :8], lora.MAIN_ROLE, lora.DEFAULT_SCALES)
      for name, on in (('base', False), ('adapter', True)):
        set_adapter(loras, on, saved)
        acc = generate(exp, sampler, frames, seed=i)
        g2.setdefault(tag + name, []).append(cos(emb(acc), ref))
        if i < 4:
          save_wav(listen / f'{p.stem}-{tag}{name}.wav', 0.8 * (acc + voc[:len(acc)]))
    print(p.stem, 'G2', {k: round(v[-1], 3) for k, v in g2.items()}, round(time.time() - t0), 's', flush=True)
  res['g2_clips'] = {k: [round(x, 4) for x in v] for k, v in g2.items()}
  res['g2_base'], res['g2_adapter'] = float(np.mean(g2['base'])), float(np.mean(g2['adapter']))
  res['g2_styled_base'] = float(np.mean(g2['styled_base']))
  res['g2_styled_adapter'] = float(np.mean(g2['styled_adapter']))

  g3 = {'base': [], 'adapter': []}
  for j, prompt in enumerate(PROMPTS):
    toks = list(np.asarray(coca.tokenize(coca.embed(prompt, use_mapper=True, seed=0))).tolist())
    toks[6:] = [-1] * 6
    frames = lora.frames_for(exp, toks, np.full((nf // 2, 8), -1), lora.MAIN_ROLE, lora.DEFAULT_SCALES)
    text = coca.embed(prompt)
    for name, on in (('base', False), ('adapter', True)):
      set_adapter(loras, on, saved)
      out = generate(exp, sampler, frames, seed=100 + j)
      g3[name].append(cos(emb(out), text))
      save_wav(listen / f'text-{j}-{name}.wav', 0.8 * out)
    print(prompt, 'G3', {k: round(v[-1], 3) for k, v in g3.items()}, flush=True)
  res['g3_prompts'] = PROMPTS
  res['g3_clips'] = {k: [round(x, 4) for x in v] for k, v in g3.items()}
  res['g3_base'], res['g3_adapter'] = float(np.mean(g3['base'])), float(np.mean(g3['adapter']))

  res["G1"] = res["g1_ce_adapter"] <= 0.90 * res["g1_ce_base"]
  res['G2'] = res['g2_adapter'] >= res['g2_base']
  res['G3'] = res['g3_adapter'] >= res['g3_base'] - 0.03
  res['PASS'] = bool(res['G1'] and res['G2'] and res['G3'])
  res['minutes'] = round((time.time() - t0) / 60, 1)
  (ROOT / 'results/gate.json').write_text(json.dumps(res, indent=1))
  print(json.dumps({k: v for k, v in res.items() if not k.endswith('_clips')}, indent=1))


if __name__ == '__main__':
  main()
