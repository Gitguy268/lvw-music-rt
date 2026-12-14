# Contributing

Thanks for helping with LvW-Music-RT.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/Gitguy268/lvw-music-rt/issues/new/choose) and use the template. Report security problems privately: see [SECURITY.md](SECURITY.md).

## Making a change

1. Fork the repository and create a branch from `main`.
2. Set it up as the README's "Train it yourself" section says.
3. Make your change. Keep commits small, each with a clear message.
4. Run the checks below and update the README if behaviour changed.
5. Open a pull request and fill in the template.

## Checks

```sh
python3 -m compileall -q tools *.py
python -I tools/test_merge.py
```

With the Magenta RT 3 weights downloaded, also run `python -I tools/parity.py` and `python -I tools/selftest.py` after changing anything in `tools/mrt.py` or `tools/lora.py`.

## Training data

Only music whose licence allows it may go into training: CC0 or CC BY (no NC, ND or SA). Each track's licence and link go in `data/credits.csv` and the model card. Songs made with LvW-Music-f4 or any ACE Music model must never be training, calibration or gate data; the ACE Music licence forbids it.
