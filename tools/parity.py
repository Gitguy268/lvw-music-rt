"""Check that the full-sequence (training) path of Magenta RT 3 matches the
step path that Music-M.rs was verified against: run encoder.body.layer +
decoder.layer_with_emits on the golden 80-frame conditioning and tokens and
compare the logits with the golden step logits (MLX fp32)."""
import argparse, pathlib, sys
import numpy as np, mlx.core as mx
import sequence_layers.mlx as sl
from magenta_rt import paths

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[0]))
from mrt import build, decoder_logits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--home', required=True)
ap.add_argument('--golden', required=True)
ap.add_argument('--dtype', default='float32')
a = ap.parse_args()
paths.set_magenta_home(a.home)
g = pathlib.Path(a.golden)
frames = np.load(g / 'llm_frames.npy')      # (T, 24)
tokens = np.load(g / 'llm_tokens.npy')      # (T, 12)
want = np.load(g / 'llm_logits.npy')        # (T, 12, V)
print('frames', frames.shape, 'tokens', tokens.shape, tokens.min(), tokens.max(), 'logits', want.shape)

exp, sampler = build(getattr(mx, a.dtype))
s = sampler.layers[0]
x = sl.Sequence(mx.array(frames[None], dtype=mx.int32), mx.ones((1, len(frames)), dtype=mx.bool_))
enc = s.encoder.body.layer(x, training=False)
y = sl.Sequence(mx.array(tokens[None], dtype=mx.int32), mx.ones((1, len(tokens)), dtype=mx.bool_))
logits = decoder_logits(s.decoder, y, {s.conditioning_name: enc})
full = np.array(logits.values.astype(mx.float32))[0]
R, C = s.decoder.config.num_reserved_tokens, s.decoder.config.codebook_size
got = np.stack([full[:, q, R + q * C:R + (q + 1) * C] for q in range(full.shape[1])], 1)
print('got', got.shape)
d = np.abs(got - want)
print('max abs diff', d.max(), 'per-frame max (first 5, last 5)', d.max(axis=(1, 2))[:5], d.max(axis=(1, 2))[-5:])
print('argmax agree', (got.argmax(-1) == want.argmax(-1)).mean())
