"""Play a band to a singer: LvW-Music-f4 writes a song, Magenta RT 3 with the
LvW-Music-RT adapter plays drums, bass and the rest live to its vocals.

  song      --song my.wav, or --caption/--lyrics to have LvW-Music-f4 write one
            (needs an ACE Music v1 Flash install, see README)
  vocals    htdemucs splits the singer out of the song
  band      `music-m generate` (Music-M.rs) plays role bass+drums+other to the
            vocals, frame by frame as it would live, and mixes them back in

The song step uses LvW-Music-f4, which is based on ACE Music v1 Flash
(ACE Music, https://acemusic.ai). Its songs are only played to here; they are
never training data for LvW-Music-RT.

Run with the Python that has demucs (see README):
  python play.py --caption "indie folk, female vocal" --lyrics lyrics.txt --out band.wav
  python play.py --song song.wav --prompt "funk band" --out band.wav"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import wave

import numpy as np

ACE_NOTE = 'Song step: LvW-Music-f4, based on ACE Music v1 Flash by ACE Music (https://acemusic.ai).'


def f4_song(a, work):
  """Render a song with LvW-Music-f4 (4 Euler steps through the hook)."""
  ace = pathlib.Path(a.ace_home)
  lyrics = pathlib.Path(a.lyrics).read_text() if a.lyrics and os.path.exists(a.lyrics) else (a.lyrics or '')
  env = dict(os.environ, PYTHONPATH=str(ace / 'hook'), AFT_STEPS='4', AFT_SAMPLER='euler', AFT_LORA=a.f4_adapter)
  runs = work / 'f4'
  cmd = [a.ace_python, '-m', 'acemusic.generate', '--models', str(ace / 'models'),
         '--target', str(ace / 'models/lm-mlx-4bit'), '--drafter', str(ace / 'models/no-drafter'),
         '--caption', a.caption, '--lyrics', lyrics, '--seed', str(a.seed), '--out', str(runs), '--quiet']
  if a.duration:
    cmd += ['--duration', str(a.duration)]
  subprocess.run(cmd, env=env, check=True, cwd=ace / 'upstream')
  wavs = sorted(runs.rglob('*.wav'), key=lambda p: p.stat().st_mtime)
  if not wavs:
    sys.exit(f'no song found in {runs}')
  return wavs[-1]


def vocals(song, out):
  """htdemucs vocals at 44.1 kHz, written as a 16-bit WAV."""
  import torch
  from demucs.apply import apply_model
  from demucs.pretrained import get_model
  pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(song), '-f', 'f32le', '-ac', '2', '-ar', '44100', '-'],
                       capture_output=True, check=True).stdout
  x = torch.from_numpy(np.frombuffer(pcm, np.float32).reshape(-1, 2).T.copy())[None]
  dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
  model = get_model('htdemucs').to(dev).eval()
  ref = x.mean(1, keepdim=True)
  mu, sd = ref.mean(), ref.std() + 1e-8
  with torch.no_grad():
    s = apply_model(model, ((x - mu) / sd).to(dev), shifts=0, split=True, overlap=0.25)[0].cpu() * sd + mu
  v = s[list(model.sources).index('vocals')].numpy().T
  with wave.open(str(out), 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.writeframes((np.clip(v, -1, 1) * 32767).astype('<i2').tobytes())


def main():
  ap = argparse.ArgumentParser(description=__doc__, epilog=ACE_NOTE,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--song', help='a song with vocals (any format ffmpeg reads)')
  ap.add_argument('--caption', help='have LvW-Music-f4 write the song from this caption')
  ap.add_argument('--lyrics', help='lyrics text or a file with them')
  ap.add_argument('--duration', type=float, help='song seconds (f4 decides when omitted)')
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--prompt', action='append', default=[], help='style for the band (text); repeatable')
  ap.add_argument('--role', default='bass+drums+other')
  ap.add_argument('--model', default='LvW-Music-RT', help='folder with q4/ (or q8/, f16/), spectrostream/, musiccoca/')
  ap.add_argument('--quant', default='q4')
  ap.add_argument('--music-m', default='music-m', help='the music-m binary from Music-M.rs')
  ap.add_argument('--ace-home', help='ACE Music v1 Flash folder with models/, upstream/ and hook/ (lvw-music-f4)')
  ap.add_argument('--ace-python', default='python', help='Python of the ACE Music install')
  ap.add_argument('--f4-adapter', help='LvW-Music-f4 adapter.safetensors')
  ap.add_argument('--out', default='band.wav')
  a = ap.parse_args()
  if not a.song and not a.caption:
    ap.error('give --song or --caption')
  if a.caption and not (a.ace_home and a.f4_adapter):
    ap.error('--caption needs --ace-home and --f4-adapter')
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    song = pathlib.Path(a.song) if a.song else f4_song(a, work)
    if a.caption:
      print(ACE_NOTE, file=sys.stderr)
    voc = work / 'vocals.wav'
    vocals(song, voc)
    cmd = [a.music_m, 'generate', '--model', a.model, '--quant', a.quant, '--input-audio', str(voc),
           '--role', a.role, '--seed', str(a.seed), '--mix', '-o', a.out]
    for p in a.prompt:
      cmd += ['--prompt', p]
    subprocess.run(cmd, check=True)
  print('wrote', a.out)


if __name__ == '__main__':
  main()
