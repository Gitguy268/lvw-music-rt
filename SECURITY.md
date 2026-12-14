# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/lvw-music-rt/security/advisories/new>

Say what you found, how to reproduce it, and your OS. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

- loading untrusted adapter, checkpoint or data files (`merge.py`, `train.py`, `gate.py`, `tools/`);
- `play.py`, which runs other programs (ffmpeg, music-m, ACE Music) with paths you give it;
- the GitHub Actions workflows in this repository.

## Supported versions

Only the `main` branch is supported.
