"""LoRA on the feed-forward layers of Magenta RT 3 (MLX), batches, loss.

Shared by train.py, gate.py and merge.py."""
import math
import zlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sequence_layers.mlx as sl
from magenta_rt.config import ROLE_NAMES
from magenta_rt.mlx import load_weights as lw
from magenta_rt.mlx import system

import mrt

MAIN_ROLE = ROLE_NAMES.index('bass+drums+other')
TOKEN_OFFSET = 7     # reserved tokens + dropout row (see Music-M.rs tools/golden.py)
RESERVED, CODEBOOK = 6, 1024
DROP = 0.15          # upstream TOKEN_DROPOUT_PROB for style, input audio and role
TRAIN_SCALES = (1.0, 1.0, 1.0)   # plain conditional; the base is guidance-distilled
DEFAULT_SCALES = (1.4, 0.6, 3.6)  # upstream recommended (musiccoca, audio, role)


class LoRALinear(nn.Module):
  def __init__(self, base: nn.Linear, r: int, alpha: float, key):
    super().__init__()
    self.base = base
    out_f, in_f = base.weight.shape
    self.lora_a = mx.random.normal((r, in_f), key=key) / math.sqrt(in_f)
    self.lora_b = mx.zeros((out_f, r))
    self.scale = alpha / r

  def __call__(self, x):
    w = self.base.weight
    y = x @ w.T.astype(x.dtype)
    if 'bias' in self.base:
      y = y + self.base.bias.astype(x.dtype)
    a, b = self.lora_a.astype(x.dtype), self.lora_b.astype(x.dtype)
    return y + ((x @ a.T) @ b.T) * self.scale

  def delta(self):
    """Weight change in nn.Linear layout (out, in), float32."""
    return (self.lora_b.astype(mx.float32) @ self.lora_a.astype(mx.float32)) * self.scale


class Net(nn.Module):
  """Encoder body + decoder without the sampler (which holds the same modules
  again and would make every weight appear twice)."""

  def __init__(self, s):
    super().__init__()
    self.enc = s.encoder.body
    self.dec = s.decoder
    self.conditioning_name = s.conditioning_name

  def logits(self, frames, targets):
    """frames (B, T, 24) int, targets (B, T, 12) in decoder token space ->
    per-codebook logits (B, T, 12, 1024) float32."""
    ones = mx.ones(frames.shape[:2], dtype=mx.bool_)
    enc = self.enc.layer(sl.Sequence(frames, ones), training=False)
    out = mrt.decoder_logits(self.dec, sl.Sequence(targets, ones), {self.conditioning_name: enc})
    v = out.values
    q = mx.arange(v.shape[2])
    idx = RESERVED + q[:, None] * CODEBOOK + mx.arange(CODEBOOK)[None, :]   # (12, 1024)
    idx = mx.broadcast_to(idx[None, None], v.shape[:2] + idx.shape)
    return mx.take_along_axis(v, idx, axis=-1).astype(mx.float32)


def build(dtype=mx.bfloat16, r=32, alpha=32.0, seed=0):
  """Base model with LoRA on every feed-forward Dense. Returns
  (exp, net, loras, sampler), loras = [(checkpoint key prefix, LoRALinear)];
  sampler is the upstream streaming sampler sharing the same layers."""
  seen = []
  orig_dense, orig_load = lw._load_dense, lw._load_jax_params
  tree = {}

  def load_params(path):
    tree['p'] = orig_load(path)
    return tree['p']

  def load_dense(mlx_dense, jax_params):
    orig_dense(mlx_dense, jax_params)
    inner = mlx_dense.inner if getattr(mlx_dense, 'inner', None) is not None else mlx_dense
    seen.append((inner, jax_params))

  lw._load_dense, lw._load_jax_params = load_dense, load_params
  try:
    exp, sampler = mrt.build(dtype)
  finally:
    lw._load_dense, lw._load_jax_params = orig_dense, orig_load
  paths = {}

  def walk(d, path):
    if isinstance(d, dict):
      paths[id(d)] = path
      for k, v in d.items():
        walk(v, path + (k,))

  walk(tree['p'], ())
  net = Net(sampler.layers[0])
  net.freeze()
  loras, key = [], mx.random.key(seed)
  for inner, params in seen:
    path = '/'.join(paths[id(params)])
    if '/ffn/' not in f'/{path}/':
      continue
    key, sub = mx.random.split(key)
    inner.linear = LoRALinear(inner.linear, r, alpha, sub)
    inner.linear.freeze()
    inner.linear.unfreeze(keys=['lora_a', 'lora_b'], recurse=False)
    loras.append((path, inner.linear))
  return exp, net, loras, sampler


def adapter_state(loras):
  return {f'{p}/lora_{n}': getattr(m, f'lora_{n}') for p, m in loras for n in 'ab'}


def load_adapter(loras, path):
  w = mx.load(path)
  for p, m in loras:
    m.lora_a, m.lora_b = w[f'{p}/lora_a'], w[f'{p}/lora_b']


def cfg_tokens(exp, scales):
  cs = [c for c in exp.input_configs if c.cfg_scale_keys]
  return [system.discretize_cfg(s, c.step, c.codebook_size - 1, c.cfg_min) + c.token_offset
          for s, c in zip(scales, cs)]


def frames_for(exp, style, audio8, role, scales, drop=None, style_drop=DROP):
  """Conditioning rows (T, 24). style: 12 ints (-1 = masked), audio8: (T, 8)
  ints, role: int or None. drop: (rng) applies condition dropout."""
  style, role = list(style), (-1 if role is None else role)
  t = len(audio8)
  aud = np.asarray(audio8, np.int64)
  if drop is not None:
    if drop.random() < style_drop:
      style = [-1] * 12
    if drop.random() < DROP:
      aud = np.full_like(aud, -1)
    if drop.random() < DROP:
      role = -1
  head = np.concatenate([np.tile(np.asarray(style)[None], (t, 1)), aud, np.full((t, 1), role)], 1) + TOKEN_OFFSET
  tail = np.tile(np.asarray(cfg_tokens(exp, scales))[None], (t, 1))
  return np.concatenate([head, tail], 1).astype(np.int32)


def to_targets(codes):
  """Raw codes (T, 12) -> decoder tokens."""
  return (np.asarray(codes, np.int64) + RESERVED + np.arange(12) * CODEBOOK).astype(np.int32)


def style_levels(style, rng):
  """Upstream inference keeps 6 of 12 style levels by default; train on both."""
  s = list(np.asarray(style).tolist())
  if rng.random() < 0.7:
    s[6:] = [-1] * 6
  return s


def tasks(rec):
  """(input codes, target codes, role) pairs of one track."""
  return [(rec['v'], rec['dbo'], MAIN_ROLE), (rec['inp'], rec['out'], int(rec['role']))]


def sample_batch(exp, recs, rng, batch, t):
  fr, tg = [], []
  for _ in range(batch):
    rec = recs[rng.integers(len(recs))]
    main = rng.random() < 0.6
    inp, out, role = tasks(rec)[0 if main else 1]
    s = rng.integers(0, len(out) - t + 1)
    # the style is the mix's own MusicCoCa, so it describes the target; mask it
    # half the time on the main task so the singer alone has to steer the band
    fr.append(frames_for(exp, style_levels(rec['style'], rng), inp[s:s + t, :8], role, TRAIN_SCALES, drop=rng,
                         style_drop=0.5 if main else DROP))
    tg.append(to_targets(out[s:s + t]))
  return mx.array(np.stack(fr)), mx.array(np.stack(tg))


def loss_fn(net, frames, targets):
  logits = net.logits(frames, targets)
  raw = targets - RESERVED - mx.arange(targets.shape[-1]) * CODEBOOK
  return nn.losses.cross_entropy(logits, raw, reduction='mean')


def track_seed(track_id):
  return zlib.crc32(str(track_id).encode())
