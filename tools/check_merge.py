"""Check a merged folder: the merged checkpoint (no adapter) gives the same
logits as the base + adapter on the golden frames. Prints both diffs.
python -I tools/check_merge.py <adapter> <merged home>"""
import os
import gc, pathlib, sys
import mlx.core as mx, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from magenta_rt import paths
import lora
g = pathlib.Path('/Volumes/SDrive/pro/Music-M.rs/.cache/golden')
fr = mx.array(np.load(g / 'llm_frames.npy')[None].astype(np.int32))
tg = mx.array(np.load(g / 'llm_tokens.npy')[None].astype(np.int32))
paths.set_magenta_home(os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3'))
_, net, loras, _ = lora.build(mx.float32)
base = np.array(net.logits(fr, tg))
lora.load_adapter(loras, sys.argv[1])
want = np.array(net.logits(fr, tg))
del net, loras; gc.collect(); mx.clear_cache()
paths.set_magenta_home(sys.argv[2])
_, net, _, _ = lora.build(mx.float32)
got = np.array(net.logits(fr, tg))
d, moved = np.abs(got - want).max(), np.abs(want - base).max()
print('merged vs base+adapter max diff', d, '| adapter moved logits by', moved)
assert d < 1e-2 * max(1.0, moved) and moved > 0, (d, moved)
print('merge ok')
