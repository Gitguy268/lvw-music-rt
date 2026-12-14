"""Unit test for merge.py on a tiny fake checkpoint (no model download).
python -I tools/test_merge.py"""
import json, pathlib, subprocess, sys, tempfile
import mlx.core as mx, numpy as np
from safetensors.numpy import save_file, load_file

root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as t:
  t = pathlib.Path(t)
  g = t / 'google'
  (g / 'checkpoints').mkdir(parents=True)
  (g / 'resources').mkdir()
  (g / 'models').mkdir()
  rng = np.random.default_rng(0)
  k1 = 'params/enc/x_layers_0/ffn/ffn_layer1'
  w = {k1 + '/kernel': rng.normal(size=(6, 4)).astype(np.float32),     # (in, out)
       k1 + '/bias': rng.normal(size=4).astype(np.float32),
       'params/enc/x_layers_0/attn/q': rng.normal(size=(6, 6)).astype(np.float32)}
  save_file(w, str(g / 'checkpoints/mrt3_base.safetensors'))
  a = rng.normal(size=(2, 6)).astype(np.float32)   # (r, in)
  b = rng.normal(size=(4, 2)).astype(np.float32)   # (out, r)
  mx.save_safetensors(str(t / 'ad.safetensors'), {k1 + '/lora_a': mx.array(a), k1 + '/lora_b': mx.array(b)})
  subprocess.run([sys.executable, '-I', str(root / 'merge.py'), str(t / 'ad.safetensors'), str(t / 'out'),
                  '--google', str(g)], check=True)
  m = load_file(str(t / 'out/checkpoints/mrt3_base.safetensors'))
  assert np.allclose(m[k1 + '/kernel'], w[k1 + '/kernel'] + (b @ a).T, atol=1e-6)
  assert np.array_equal(m[k1 + '/bias'], w[k1 + '/bias'])
  assert np.array_equal(m['params/enc/x_layers_0/attn/q'], w['params/enc/x_layers_0/attn/q'])
  assert json.loads((t / 'out/merge.json').read_text())['patched_kernels'] == 1
print('merge test ok')
