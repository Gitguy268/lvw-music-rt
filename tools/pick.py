"""Pick likely-vocal CC-BY / CC0 Jamendo tracks from JamendoMaxCaps metadata.

Jamendo's vocal/instrumental flag says 'instrumental' for every row, so this
ranks by other hints (singer gender, lyric language, vocal-heavy genres);
Demucs confirms vocals later. At most 2 tracks per artist; a fixed set of
artists is held out for the gate."""
import json, random, sys
VOCAL_GENRES = {'pop', 'rock', 'hiphop', 'rap', 'folk', 'indie', 'singersongwriter', 'rnb', 'soul',
                'punk', 'reggae', 'country', 'blues', 'funk', 'alternative', 'poprock', 'metal', 'gospel'}
rows = [json.loads(l) for l in open(sys.argv[1])]
random.seed(0)
random.shuffle(rows)
def score(r):
  m = r.get('musicinfo') or {}
  g = set((m.get('tags') or {}).get('genres') or [])
  return 2 * bool(m.get('gender')) + 2 * bool(m.get('lang')) + bool(g & VOCAL_GENRES)
ok = [r for r in rows if r.get('audiodownload_allowed') and 75 <= int(r['duration']) <= 480 and score(r) > 0]
ok.sort(key=score, reverse=True)
per, out = {}, []
for r in ok:
  if per.get(r['artist_id'], 0) < 2:
    per[r['artist_id']] = per.get(r['artist_id'], 0) + 1
    out.append(r)
artists = sorted({r['artist_id'] for r in out})
random.shuffle(artists)
held = set(artists[:40])
for r in out[: int(sys.argv[2])]:
  r['split'] = 'heldout' if r['artist_id'] in held else 'train'
  print(json.dumps({k: r[k] for k in ('id', 'name', 'artist_id', 'artist_name', 'album_name', 'license_ccurl',
                                      'shareurl', 'audiodownload', 'duration', 'releasedate', 'split', 'musicinfo')}))
