# Decisions

## 27 December 2026: build order changed (approved by Ali)

The plan checks Hinglish quality first and benchmarks Render before phase 3. Ali asked for phases 2 to 5 to be
built now, so both checks come later. If the embedding model fails either check, the plan's stop rule still applies
and some of this work may need redoing.

## 27 December 2026: evidence label before any pairs are labelled (approved by Ali)

The plan sets the threshold `t` from 150 pairs labelled by Ali. Until those labels exist, `threshold` is null in
`data/settings.json`. In that state:

- the best sentence is shown as `possible_evidence`, never as `portfolio_evidence_found`
- the gate does not affect the ranking
- the results page says "Not evaluated yet"

## 27 December 2026: details the plan left open

- **Reader model:** `openai/gpt-oss-20b` is suggested in `.env.example`. Groq's docs listed it as a production model with
  strict structured output on this date.
- **Skill tags:** Claude drafted the 40 tags in `app/schemas.py`. Ali may edit them before labelling starts.
- **BM25:** k1 = 1.5, b = 0.75, no stopword list, and an idf that cannot go negative, so a score of 0 means no shared word.
- **Embeddings:** each text is embedded on its own. In a batch, padding shifted similarities slightly, and the evidence
  threshold needs the same text to get the same number every time.
- **Rounding:** cosines are rounded to 6 decimals so that equal texts tie.
- **"No strong match"** looks at the people shown, not at everyone who was eligible.
- **Pages return HTTP 200 with a message** for form errors. The API returns 422, 429 and 503 as planned.
- **Reranker:** not built. The plan allows it only after the Render benchmark. On Ali's Mac the benchmark peaked at about
  240 MB without it and 410 MB with it, against a 450 MB target. Those are not Render figures.

## 27 December 2026: stricter test rules, after an independent review

The review showed that settings could be changed after a test run and the test repeated without any warning. Now:

- the first command that uses the test briefs writes `data/test_lock.json`, and any later change to the briefs, profiles,
  reader prompt or ranking settings stops every test command. Only `live_label_downgraded` may change after that, because
  the plan requires it if the judged quotes fall below 80%
- grades carry a hash of what the grader saw, so an edited profile or brief must be graded again
- the threshold figures are recalculated from the labelled pairs before a test command runs
- quotes can be judged only after all test grades exist
- two label files were added to the plan's list: `reader.csv` and `hinglish.csv`

The lock does not cover the ranking code, so commit everything before the first test command.

## 27 December 2026: reader prompt and settings, after the first live calls

The prompt was tuned on the café brief, which must therefore be one of Ali's dev briefs, and on a few made-up ones. These
were spot checks, not an accuracy measurement.

- **Prompt:** the first version dropped "Food ka kaam kiya ho toh best". It now asks the model to cover every phrase.
- **Temperature 0:** with the provider's default, the same brief gave different output languages on two runs.
- **Medium reasoning:** with low, budgets and deadlines were repeated as requirements. Medium uses about 2,500 tokens per
  brief instead of 1,400. The account's limits were 100 requests a day and 8,000 tokens a minute.

A Render-like container on Ali's Mac (0.1 CPU, 512 MB) started in 24 seconds, peaked at 213 MB and matched in 0.8 seconds
at the 95th percentile over 24 requests. The image also builds for Render's processor type. These are not Render figures.

## 27 December 2026: first checks on Render

- **Café brief:** 6,000 rupees, 14 days, Hindi and English as output languages, every requirement in English.
- **Memory and speed:** 293.5 MB peak. 40 matches of one five-requirement brief took 0.47 seconds at the 95th percentile,
  internet time included. This is not yet the plan's benchmark, which uses the dev briefs and also tries 48 reranks.
- **Visitor limit:** a faked `X-Forwarded-For` header got around it. The app now uses Cloudflare's `CF-Connecting-IP`,
  which Cloudflare refused to let a client fake. If the app moves to another host, check this again.

## 27 December 2026: AI writes and labels the evaluation data (decided by Ali)

This replaces the rule in the plan and `CLAUDE.md` that Ali writes every brief and label by hand. Ali asked Claude to do it.

- **What this costs:** Claude also drafted the profiles, so the same kind of model wrote the data and judges it. The results
  are weaker evidence than human grading, and the README and results page say so.
- **What still holds:** separate agents wrote the profiles, dev briefs, test briefs and Hinglish examples, without seeing each
  other's files. Graders see only what `label.py` shows: no method, rank, score, similarity or decoy status. The test lock
  and every other rule are unchanged.
- **Reader check:** the reader is a different model, `openai/gpt-oss-20b`, so Claude never marks Claude's reading.

## 27 December 2026: dev results and settings

- **Evidence threshold:** no cut-off came near the 80% precision target on 150 labelled dev pairs. The best reached 35% on
  20 pairs. So quotes are "possible evidence", weaker ones are hidden, and the gate stays out of the ranking.
- **Fallback rule changed, before any test run:** the plan took the most precise cut-off, 0.69. On the café brief it hid
  every quote, good ones included. The fallback is now the cut-off with the best F2 score on the same dev pairs, which finds
  most of the good quotes at the cost of more weak ones. It chose 0.58, with 22%
  precision on 59 pairs. The label still says "possible evidence".
- **k = 10**, by the plan's rule: ProofMatch's dev nDCG@5 was 0.913 with 10 and 0.825 with 60. BM25 scored 0.842. The setting
  was chosen on these same 10 briefs, so the dev figure is optimistic.
- **Reader fix:** Groq rejected one Hinglish reply because the model invented a skill tag. The prompt now lists the tags, and a
  retry after bad output uses temperature 0.5 instead of repeating the same answer.

## Open

- **Render benchmark, how to run it:** Render's free plan has no shell and no one-off jobs, so `scripts/benchmark.py` cannot
  simply be started there. One option, not tried yet, is to set the service's Docker command for one deploy to
  `sh -c "python scripts/benchmark.py; exec uvicorn app.main:app --host 0.0.0.0 --port 10000"` and read the figures in the
  logs. `/api/health` also reports peak memory.
- **Render benchmark, which briefs:** the plan asks for dev briefs, but the Docker image leaves out `data/briefs.json` to
  keep test briefs out of it. Ali to decide between a dev-only copy and the built-in timing briefs.
