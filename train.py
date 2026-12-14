"""Train the LoRA on Magenta RT 3 (MLX, this Mac).

python -I train.py [--steps 1500] [--batch 2] [--frames 128] [--out ckpt]
Resumes from <out>/last.safetensors if present. Adapters every 100 steps."""
import os
import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools'))
from magenta_rt import paths  # noqa: E402

paths.set_magenta_home(os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3'))
import lora  # noqa: E402


def load_split(split):
  cand = {json.loads(l)['id']: json.loads(l)['split'] for l in open(ROOT / 'data/candidates.jsonl')}
  recs = []
  for p in sorted((ROOT / 'data/tok').glob('*.npz')):
    if p.name.endswith('.tmp.npz') or cand.get(p.stem) != split:
      continue
    z = np.load(p)
    recs.append({k: z[k] for k in ('v', 'dbo', 'inp', 'out', 'role', 'style')} | {'id': p.stem})
  return recs


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--steps', type=int, default=1500)
  ap.add_argument('--batch', type=int, default=2)
  ap.add_argument('--frames', type=int, default=128)
  ap.add_argument('--lr', type=float, default=1e-4)
  ap.add_argument('--rank', type=int, default=32)
  ap.add_argument('--out', default='ckpt')
  a = ap.parse_args()
  out = ROOT / a.out
  out.mkdir(exist_ok=True)

  recs = load_split('train')
  print(f'{len(recs)} train tracks', flush=True)
  exp, net, loras, _ = lora.build(r=a.rank, alpha=float(a.rank))
  n = sum(v.size for _, v in tree_flatten(net.trainable_parameters()))
  print(f'{len(loras)} LoRA layers, {n / 1e6:.1f}M trainable', flush=True)
  mx.clear_cache()
  mx.reset_peak_memory()

  warm = min(50, max(1, a.steps // 10))
  sched = optim.join_schedules([optim.linear_schedule(1e-7, a.lr, warm),
                                optim.cosine_decay(a.lr, a.steps - warm, a.lr * 0.1)], [warm])
  opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
  start = 0
  if (out / 'last.safetensors').exists():
    lora.load_adapter(loras, str(out / 'last.safetensors'))
    st = json.loads((out / 'last.json').read_text())
    start = st['step']
    opt.state = tree_unflatten(list(mx.load(str(out / 'opt.safetensors')).items()))
    print(f'resumed at step {start}', flush=True)

  vg = nn.value_and_grad(net, lora.loss_fn)

  def step(frames, targets):
    loss, g = vg(net, frames, targets)
    g, _ = optim.clip_grad_norm(g, 1.0)
    opt.update(net, g)
    return loss

  rng = np.random.default_rng(1000 + start)
  log = open(ROOT / 'logs/train.jsonl', 'a')
  t0, run = time.time(), []
  for i in range(start, a.steps):
    frames, targets = lora.sample_batch(exp, recs, rng, a.batch, a.frames)
    loss = step(frames, targets)
    mx.eval(loss, net.trainable_parameters(), opt.state)
    run.append(loss.item())
    if (i + 1) % 10 == 0:
      dt = (time.time() - t0) / len(run)
      rec = dict(step=i + 1, loss=round(float(np.mean(run)), 4), s_per_step=round(dt, 2),
                 lr=float(sched(mx.array(i + 1))), mem_gb=round(mx.get_peak_memory() / 1e9, 2))
      print(json.dumps(rec), flush=True)
      log.write(json.dumps(rec) + '\n')
      log.flush()
      t0, run = time.time(), []
    if (i + 1) % 100 == 0 or i + 1 == a.steps:
      ad = lora.adapter_state(loras)
      mx.save_safetensors(str(out / f'adapter-{i + 1:05d}.safetensors'), ad)
      mx.save_safetensors(str(out / 'last.safetensors'), ad)
      mx.save_safetensors(str(out / 'opt.safetensors'), dict(tree_flatten(opt.state)))
      (out / 'last.json').write_text(json.dumps({'step': i + 1}))


if __name__ == '__main__':
  main()
