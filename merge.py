"""Merge an adapter into Google's checkpoint, keeping its exact layout.

Copies <google home>/checkpoints/mrt3_base.safetensors to <out>/checkpoints/
and overwrites only the feed-forward kernels in place (same dtype, shape and
offsets), so `music-m convert --from <out>` reads it like Google's download.
resources/ and models/ are linked from the Google folder.

python -I merge.py ckpt/adapter-01500.safetensors <out dir> [--google <home>]"""
import argparse
import json
import os
import pathlib
import shutil
import struct
import sys

import mlx.core as mx
import numpy as np

GOOGLE = os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3')


def header(path):
  with open(path, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def deltas(adapter, scale):
  """{kernel key: delta in kernel layout (in, out), float32}."""
  w = mx.load(adapter)
  out = {}
  for k in w:
    if k.endswith('/lora_a'):
      p = k[: -len('/lora_a')]
      a = np.array(w[k].astype(mx.float32))
      b = np.array(w[p + '/lora_b'].astype(mx.float32))
      out[p + '/kernel'] = (b @ a * scale).T
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('adapter')
  ap.add_argument('out')
  ap.add_argument('--google', default=GOOGLE)
  ap.add_argument('--alpha-over-r', type=float, default=1.0)
  a = ap.parse_args()
  src = pathlib.Path(a.google) / 'checkpoints/mrt3_base.safetensors'
  out = pathlib.Path(a.out)
  (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
  for d in ('resources', 'models'):
    if not (out / d).exists():
      os.symlink(pathlib.Path(a.google) / d, out / d)
  dst = out / 'checkpoints/mrt3_base.safetensors'
  shutil.copyfile(src, dst)
  hdr, base = header(dst)
  dl = deltas(a.adapter, a.alpha_over_r)
  assert dl, 'no LoRA weights in adapter'
  with open(dst, 'r+b') as f:
    for k, d in dl.items():
      info = hdr[k]
      assert info['dtype'] == 'F32' and list(info['shape']) == list(d.shape), (k, info, d.shape)
      s, e = info['data_offsets']
      f.seek(base + s)
      w = np.frombuffer(f.read(e - s), '<f4').reshape(d.shape)
      new = (w + d).astype('<f4')
      f.seek(base + s)
      f.write(new.tobytes())
  # check: every patched kernel moved by exactly its delta, nothing else changed
  with open(src, 'rb') as f0, open(dst, 'rb') as f1:
    for k, info in hdr.items():
      if k == '__metadata__':
        continue
      s, e = info['data_offsets']
      f0.seek(base + s)
      f1.seek(base + s)
      x0, x1 = f0.read(e - s), f1.read(e - s)
      if k in dl:
        diff = np.frombuffer(x1, '<f4') - np.frombuffer(x0, '<f4')
        assert np.allclose(diff, dl[k].ravel(), atol=1e-5), k
      else:
        assert x0 == x1, k
  meta = {'adapter': pathlib.Path(a.adapter).name, 'patched_kernels': len(dl)}
  (out / 'merge.json').write_text(json.dumps(meta, indent=1))
  print(json.dumps(meta))


if __name__ == '__main__':
  main()
