# Evaluation steps

The order matters. The first test command locks the briefs, profiles, settings and reader prompt. The files to write by
hand are described in [file formats](file-formats.md). After any edit to `data/profiles.json`, run
`python scripts/build_index.py` again.

```bash
python scripts/check_hinglish.py              # does the reader keep the meaning?
python scripts/label.py grades --split dev
python scripts/evaluate.py --split dev
python scripts/evaluate.py --split dev --reader   # reader accuracy
python scripts/label.py pairs                 # 150 pairs, then:
python scripts/choose_threshold.py            # repeat the two dev steps after this
# copy the k and gate_affects_ranking it recommends into data/settings.json, set "frozen": true and commit
python scripts/label.py grades --split test
python scripts/label.py claims
python scripts/label.py second
python scripts/evaluate.py --split test
python scripts/evaluate.py --split test --reader
```

`python scripts/save_samples.py d01 d02 d03` reads three dev briefs with the real reader and saves them as the home page samples.

Run these with the virtual environment active (`source .venv/bin/activate`).
