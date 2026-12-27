# Data card

## Freelancer profiles (`data/profiles.json`)

- **Origin:** 80 synthetic profiles with 240 work items, drafted by Claude on 27 December 2026. No real person's profile
  or portfolio was used. Names and small businesses are invented and were not searched, so one could match a real name
  by chance. Real tools and platforms, such as Figma and Instagram, are mentioned.
- **Review:** a second LLM pass, without access to any brief. No human review yet.
- **Categories:** video editing, graphic design, web development and content writing. Each is the primary category of 20
  people: 16 normal and 4 decoys. 16 normal people also have a secondary category, so each category has 24 people before
  the budget and language filters.
- **Decoys:** 16 profiles list 15 or more skills over unrelated or vague work. Their ids are in `data/decoys.json`, which
  only the evaluation script and data tests read. The app and the Docker image do not have that file.
- **Order of work:** the profiles were drafted before any test brief existed, by agents told not to read any brief.
- **A different model reads briefs:** Claude drafted the profiles, and the suggested reader is `openai/gpt-oss-20b`.
- **Not in the data:** ratings, college and years of experience.

## Briefs and labels

These are synthetic: LLM-written briefs and LLM-judged labels (Claude), made by separate agents. The brief reader is a
different model, so no model marks its own reading.

| File | Contents | Status |
| --- | --- | --- |
| `data/briefs.json` | 10 dev and 20 test briefs with correct fields | Written; the café brief is a dev brief |
| `data/hinglish_validation.json` | 25 Hinglish requirements with expected results | Written |
| `data/labels/` | Grades, evidence pairs, judged quotes, second grader | Dev done, test not started |

How the judge was instructed: [judge instructions](judge-instructions.md).

## Limits

- After the profiles were edited to remove unsupported skills, the `seo` tag is on two normal profiles and many decoys. That
  makes the skill-tag baseline look worse than it might on real data. Compare ProofMatch with BM25 and embeddings first.

- Synthetic portfolios are tidier than real ones, so results say nothing certain about a real marketplace.
- The same 80 people serve the dev and test briefs.
- Decoys are easier to define than real keyword stuffing, which can be subtler.
- Prices, languages and cities were chosen for variety. They are not market statistics.
- The 150 evidence pairs are spread evenly over similarity, so precision on them can differ from precision on the quotes
  people actually see. That is measured separately on about 100 test quotes.
