"""Self-test: the LoRA-wrapped model (adapter zero) reproduces Google's golden
step logits (Music-M.rs .cache/golden, MLX fp32) in bfloat16, and the loss
of the golden tokens is finite. python -I tools/selftest.py"""
import os
import pathlib, sys
import mlx.core as mx, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from magenta_rt import paths
paths.set_magenta_home(os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3'))
import lora
g = pathlib.Path('/Volumes/SDrive/pro/Music-M.rs/.cache/golden')
exp, net, loras, _ = lora.build()
assert len(loras) == 52, len(loras)  # 2 per block: encoder 10, temporal 10, depth 6
fr = mx.array(np.load(g / 'llm_frames.npy')[None].astype(np.int32))
tg = mx.array(np.load(g / 'llm_tokens.npy')[None].astype(np.int32))
got = np.array(net.logits(fr, tg))[0]
want = np.load(g / 'llm_logits.npy')
agree = (got.argmax(-1) == want.argmax(-1)).mean()
print('max abs diff', np.abs(got - want).max(), 'argmax agree', agree)
assert agree > 0.95, agree
loss = lora.loss_fn(net, fr, tg).item()
print('golden token loss', loss)
assert np.isfinite(loss) and loss < 6.0
# the frame builder makes the same rows as golden.py for the golden settings
f0 = np.load(g / 'llm_frames.npy')[0]
mine = lora.frames_for(exp, (f0[:12] - lora.TOKEN_OFFSET).tolist(), (f0[None, 12:20] - lora.TOKEN_OFFSET), int(f0[20] - lora.TOKEN_OFFSET), lora.DEFAULT_SCALES)[0]
assert (mine == f0).all(), (mine, f0)
print('selftest ok')
