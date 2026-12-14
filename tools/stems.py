"""Stage A: split each downloaded track with Demucs (htdemucs) and keep a
40 s segment with steady vocals. Writes <out>/<id>.npz (stems at 48 kHz,
float16, order drums, bass, other, vocals) and appends a line to
<out>/stems.jsonl. Tracks with too little singing are logged and skipped.

Run with the demucs venv: python -I tools/stems.py <mp3 dir> <out dir>"""
import json, pathlib, subprocess, sys, time
import numpy as np, torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

SEG = 40          # seconds kept per track
SR_IN, SR_OUT = 44100, 48000


def decode(path, sr, start, dur):
  cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-t', str(dur), '-i', str(path),
         '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-']
  a = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
  return a.reshape(-1, 2)


def resample(x, sr_in, sr_out):
  cmd = ['ffmpeg', '-v', 'error', '-f', 'f32le', '-ac', '2', '-ar', str(sr_in), '-i', '-',
         '-f', 'f32le', '-ac', '2', '-ar', str(sr_out), '-']
  y = np.frombuffer(subprocess.run(cmd, input=x.astype(np.float32).tobytes(), capture_output=True,
                                   check=True).stdout, np.float32)
  return y.reshape(-1, 2)


def best_window(vox, mix, sr, seg):
  """Start (s) of the seg-second window where vocals are present the longest."""
  hop = sr  # 1 s blocks
  n = len(vox) // hop
  v = np.sqrt((vox[: n * hop] ** 2).reshape(n, -1).mean(1) + 1e-12)
  m = np.sqrt((mix[: n * hop] ** 2).reshape(n, -1).mean(1) + 1e-12)
  active = (v > 0.18 * m) & (m > 1e-3)
  if n < seg:
    return None, 0.0
  c = np.convolve(active.astype(float), np.ones(seg), 'valid')
  i = int(c.argmax())
  return i, float(c[i] / seg)


def main():
  src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
  out.mkdir(parents=True, exist_ok=True)
  log = out / 'stems.jsonl'
  done = {json.loads(l)['id'] for l in open(log)} if log.exists() else set()
  dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
  model = get_model('htdemucs').to(dev).eval()
  assert list(model.sources) == ['drums', 'bass', 'other', 'vocals']
  while True:
    todo = [p for p in sorted(src.glob('*.mp3')) if p.stem not in done]
    if not todo:
      if (src / 'ALL_DONE').exists():
        break
      time.sleep(30)
      continue
    for p in todo:
      t0 = time.time()
      rec = {'id': p.stem}
      try:
        dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                    'csv=p=0', str(p)], capture_output=True, text=True).stdout.strip())
        # look at up to 120 s from 15% into the song (skips most intros)
        start = round(min(dur * 0.15, max(0.0, dur - 120)), 2)
        x = decode(p, SR_IN, start, min(120, dur - start))
        if len(x) < SEG * SR_IN:
          raise ValueError('too short')
        wav = torch.from_numpy(x.T.copy())[None]
        ref = wav.mean(1, keepdim=True)
        mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
          s = apply_model(model, ((wav - mu) / sd).to(dev), shifts=0, split=True, overlap=0.25,
                          progress=False)[0].cpu() * sd + mu
        s = s.numpy()  # (4, 2, T)
        i, frac = best_window(s[3].T, x, SR_IN, SEG)
        rec.update(start=start + (i or 0), vocal_frac=round(frac, 3))
        if i is None or frac < 0.6:
          rec['skip'] = 'little singing'
        else:
          seg = s[:, :, i * SR_IN:(i + SEG) * SR_IN]
          st = np.stack([resample(seg[k].T, SR_IN, SR_OUT) for k in range(4)])  # (4, T, 2)
          st = st[:, : SEG * SR_OUT]
          np.savez(out / f'{p.stem}.npz', stems=st.astype(np.float16))
      except Exception as e:  # keep going; the log says why
        rec['skip'] = f'error: {e}'[:200]
      rec['sec'] = round(time.time() - t0, 1)
      with open(log, 'a') as f:
        f.write(json.dumps(rec) + '\n')
      done.add(p.stem)
      print(json.dumps(rec), flush=True)


if __name__ == '__main__':
  main()
