"""Stage B: SpectroStream tokens and MusicCoCa style for each Demucs segment.

For each <id>.npz from stems.py it writes data/tok/<id>.npz with
  v, dbo        tokens (T, 12) of the vocals and of drums+bass+other
                (the main task: accompany a singer, role bass+drums+other)
  role          one more role picked per track (index into ROLE_NAMES)
  inp, out      tokens of the mix without that role's stems, and of those stems
  style         12 MusicCoCa tokens of the full mix (middle 10 s)
  style_emb     the raw MusicCoCa embedding (for scoring)
Held-out tracks also keep vocals and mix audio (float16, 48 kHz) for the gate.
Stems are deleted after a track is done.

Run with the mrt-ref venv: python -I tools/tokens.py <stems dir> <candidates.jsonl> <out dir> [worker k of n]"""
import os
import json, pathlib, sys, time, zlib
import numpy as np
from magenta_rt import paths, musiccoca, audio as mrt_audio
from magenta_rt.config import ROLE_NAMES

paths.set_magenta_home(os.environ.get('MAGENTA_HOME', '/Volumes/SDrive/pro/Music-M.rs/.cache/google-mrt3'))
from magenta_rt.mlx.spectrostream import encode as ss  # noqa: E402

STEM = {'drums': 0, 'bass': 1, 'other': 2}  # vocals = 3


def main():
  src, cand, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
  out.mkdir(parents=True, exist_ok=True)
  split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(cand)}
  k, n = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
  fn, st0 = ss.load_step_encoder()
  coca = musiccoca.MusicCoCa()
  enc = lambda a: ss.encode_audio(np.ascontiguousarray(a, np.float32), fn, st0).astype(np.int16)
  while True:
    todo = [p for p in sorted(src.glob('*.npz')) if not (out / p.name).exists()
            and zlib.crc32(p.stem.encode()) % n == k]
    if not todo:
      if (src / 'ALL_DONE').exists():
        break
      time.sleep(30)
      continue
    for p in todo:
      t0 = time.time()
      try:
        s = np.load(p)['stems'].astype(np.float32)  # (4, T, 2)
      except Exception:
        time.sleep(5)  # still being written
        continue
      mix = s.sum(0)
      peak = max(1.0, float(np.abs(mix).max()))
      s, mix = s / peak, mix / peak
      rng = np.random.default_rng(zlib.crc32(p.stem.encode()))
      role = int(rng.integers(0, len(ROLE_NAMES) - 1))  # any role but bass+drums+other
      idx = [STEM[n] for n in ROLE_NAMES[role].split('+')]
      tgt = s[idx].sum(0)
      mid = len(mix) // 2
      emb = coca.embed(mrt_audio.Waveform(mix[mid - 240000:mid + 240000], 48000))
      rec = dict(v=enc(s[3]), dbo=enc(s[:3].sum(0)), role=np.int8(role), inp=enc(mix - tgt), out=enc(tgt),
                 style=np.asarray(coca.tokenize(emb), np.int16), style_emb=np.asarray(emb, np.float32))
      if split.get(p.stem) == 'heldout':
        rec.update(vocals=s[3].astype(np.float16), mix=mix.astype(np.float16), dbo_wav=s[:3].sum(0).astype(np.float16))
      tmp = out / f'{p.stem}.tmp.npz'
      np.savez(tmp, **rec)
      tmp.rename(out / p.name)
      p.unlink()
      print(p.stem, split.get(p.stem), ROLE_NAMES[role], rec['v'].shape, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
  main()
