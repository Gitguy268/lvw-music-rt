"""Write CREDITS.csv: every Jamendo track whose tokens are in data/tok (the tracks the adapter saw or was gated on)."""
import csv, json, pathlib, sys

root = pathlib.Path(__file__).resolve().parent.parent
used = {p.stem for p in (root / 'data/tok').glob('*.npz') if not p.name.startswith('._')}
rows = [json.loads(l) for l in open(root / 'data/candidates.jsonl')]
rows = [r for r in rows if r['id'] in used]
assert len(rows) == len(used), f'{len(used) - len(rows)} token files have no candidate row'
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else root / 'CREDITS.csv')
with open(out, 'w', newline='') as f:
  w = csv.writer(f)
  w.writerow(['jamendo_id', 'title', 'artist', 'album', 'license', 'url', 'split'])
  for r in sorted(rows, key=lambda r: (r['split'], r['artist_name'].lower(), r['name'].lower())):
    w.writerow([r['id'], r['name'], r['artist_name'], r['album_name'], r['license_ccurl'], r['shareurl'], r['split']])
print(len(rows), 'tracks ->', out)
