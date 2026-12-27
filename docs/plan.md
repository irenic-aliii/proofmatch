# ProofMatch: build plan (revision 3)

> **Approving this saves the plan to `docs/plan.md` and nothing else.** `CLAUDE.md` and phase 1 wait for a separate go-ahead from Ali.

## Context

New marketplaces and new freelancers have no ratings to rank on. ProofMatch takes a client brief (English or Hinglish) and returns up to five freelancers. For each requirement it quotes a portfolio line, or says "no evidence found".

The folder is empty apart from the private brief and `.gitignore`, and is linked to the empty public repo. There is no existing code to reuse.

### Fixed decisions

- The LLM only turns the brief into fields. It never ranks people.
- FastAPI, Jinja, HTMX, SQLite, FastEmbed. No LangChain, no vector database, no trained model.
- Ratings, college, city and years of experience are never ranking inputs.
- Four methods compared: skill tags, BM25, embeddings, ProofMatch.
- Ali labels all evaluation data by hand. Claude never generates labels or invents results.
- Synthetic data is marked synthetic in the data and on the page.
- Portfolio text is supporting evidence, not a verified skill. The page says so.
- Ali does every commit and push. Claude only writes and tests code.
- Render's free plan. Exactly 80 unique profiles: 64 normal and 16 keyword-stuffed decoys, 3 work items each.

## 1. Success metrics (fixed before matching work)

| Measure | How | Goal |
| --- | --- | --- |
| nDCG@5 (primary) | Hand grades 0–3 on 20 test briefs | Higher than the strongest single baseline |
| Precision@3 | Share of the top 3 graded 2 or 3 | Report for all four |
| Decoys in top 5 | Average per brief | 0.25 or fewer |
| Evidence precision | About 100 quoted evidence claims, judged by hand | 80% or more |
| Reader accuracy | Output against hand-written fields; English and Hinglish separately | Budget and deadline 90%, requirements found 80% |
| Peak memory on Render | Measured in phase 2 | Under 450 MB of 512 MB |
| Match time on Render | 95th percentile, warm, without the LLM | Under 3 seconds |

These are goals, not promises. Missed goals are published.

**Grades:** 3 = portfolio supports nearly every must-have. 2 = worth contacting. 1 = related work only. 0 = not suitable.

## 2. Data

### Brief schema

| Field | Meaning | Used for |
| --- | --- | --- |
| `original_text` | The client's exact words, attached by our code, not the LLM | Display only |
| `is_brief` | False for nonsense | Stops matching |
| `category` | Video editing, graphic design, web development, content writing, or `other` | **Hard filter** |
| `requirements[]` | `id`, `text_en`, `source_text?`, `kind` (must/nice), `skill_tags[]` | **Ranking**, using `text_en` only |
| `budget_total_inr?` | Total budget | **Hard filter** |
| `communication_languages[]` | Languages the client wants to talk in; empty unless stated | **Hard filter** |
| `output_languages[]` | Languages the finished work must be in, such as Hindi and English captions | Becomes a requirement that needs evidence; not a filter |
| `deadline_days?` | Deadline | **Information only** |
| `deliverables[]`, `missing[]` (at most 3) | What to make; what the client forgot | Display only |

**Deadline:** we have no availability data, so it never filters or ranks. The page says "Confirm this deadline with the freelancer."

**Output languages:** if no requirement mentions a stated output language, the code adds one, such as "Deliver in Hindi and English". The client can see and edit it.

### Freelancer schema

`id`, `name`, `primary_category`, `secondary_category?`, `city` (display only), `communication_languages[]`, `skills[]`, `min_project_inr`, `origin` (synthetic/real), `items[]` (`id`, `title`, `description` of 2–4 sentences).

`skills` and `skill_tags` share one fixed list of about 40 tags. Ratings, college and years of experience do not exist in the schema.

### Category distribution

There are exactly 80 unique freelancers, `f001` to `f080`. Each is stored once, so a second category is a field on that person and never a second profile.

- **Primary:** everyone has exactly one. Each category is primary for 20 people: 16 normal and 4 decoys.
- **Secondary:** optional, at most one, and different from the primary. In each category, 4 of the 16 normal people have one, backed by at least one work item in it. Decoys never have one.
- Secondary categories follow a fixed cycle: video editing → graphic design → web development → content writing → video editing.
- Primary and secondary count equally for eligibility and never affect the score.

| Category | Primary normal | Secondary normal | Decoys | Eligible before other filters |
| --- | --- | --- | --- | --- |
| Video editing | 16 | 4 | 4 | 24 |
| Graphic design | 16 | 4 | 4 | 24 |
| Web development | 16 | 4 | 4 | 24 |
| Content writing | 16 | 4 | 4 | 24 |

The rows add up to 96 because 16 people count in two categories. Budget and language filters reduce these numbers per brief, and the results report the actual pool size.

A data test fails unless there are 80 unique IDs, 16 unique decoy IDs that all exist, and exactly the counts above.

### Match schema

`freelancer`, `score`, `evidence_count`, `possible_count`, `total`, `evidence[]` (`requirement_id`, `status`, `item_id?`, `quote?`). `status` is `portfolio_evidence_found`, `possible_evidence` or `no_evidence_found`. `evidence_count` never includes possible evidence.

### English and Hinglish

`bge-small-en-v1.5` only understands English, so BM25 and embeddings only ever see `text_en`.

1. The reader rewrites every requirement in plain English and copies the client's phrase into `source_text`. If that phrase isn't an exact part of the original, the code clears it.
2. The code checks `text_en` for Devanagari letters and common Hinglish words. A failure uses the one retry, then shows the field for the client to fix.
3. The manual form runs the same check: Devanagari is blocked, and likely Hinglish gets a warning.
4. **Condition for keeping bge-small:** at least 90% of the validation fixture below comes out with the right meaning in English, and no negation is reversed. If not, stop and decide with Ali.

**Validation fixture:** `data/hinglish_validation.json` holds at least 20 short Hinglish requirements, separate from all 30 briefs.

- At least 4 examples each of negation, code-switching, amounts, deliverables and ambiguity.
- Each has `id`, `type`, `text` and the expected result: English meaning, must/nice, and any amount, count or language. Ambiguous examples say what the reader should list as missing instead of guessing.
- Ali writes the expected results by hand **before** seeing any reader output. Claude doesn't write or change them.
- `check_hinglish.py` runs the real reader, checks amounts, counts and languages itself, and shows the English for Ali to mark right or wrong. Results are reported by type.
- The prompt may be improved using this fixture and the dev briefs, so its score is a tuning check, not a held-out result. The test briefs are never used for tuning. Their Hinglish accuracy is measured once, after the freeze.

Separate automated tests, with a faked LLM, cover code-switched lines such as "8 reels chahiye, clean style, zyada flashy nahi", including negation, mixed scripts and amounts like "6k".

### Files

- `data/profiles.json`: drafted by Claude, edited by Ali. The brief reader is a different model. IDs are shuffled so they don't reveal decoys.
- `data/decoys.json`: decoy IDs, read only by `evaluate.py` and the data test.
- `data/briefs.json`: 30 briefs written by Ali with correct fields; 10 `dev`, 20 `test`; about 8 Hinglish (3 dev, 5 test).
- `data/hinglish_validation.json`: the reader's validation fixture, described above.
- `data/labels/`: `grades.csv`, `pairs.csv`, `claims.csv`, `second_grader.csv`.

## 3. Ranking

### Step 1: who is eligible

The same filters apply to all four methods:

1. `category` is the freelancer's primary or secondary category. For `other`, the client must pick one of the four or stop.
2. `min_project_inr` ≤ `budget_total_inr`. Skipped if there is no budget.
3. At least one shared communication language. Skipped if none is stated.

### Step 2: score each requirement

For requirement *j* and freelancer *f*, `s(f,j)` is between 0 and 1. Item text is the title plus description. "Eligible items" are the work items of everyone who passed step 1.

| Method | `s(f,j)` |
| --- | --- |
| Skill tags | Share of the requirement's tags that the person lists; 0 if it has none |
| BM25 | Best item's BM25 score, then scaled across eligible freelancers |
| Embeddings | Best item's cosine similarity, then scaled across eligible freelancers |
| ProofMatch | Best item's `RRF(i,j)`, multiplied by the evidence gate |

For BM25 and embeddings, separately for each requirement *j* and in this order:

```text
1. Best item:   b(f,j) = max over items i of f of raw(i,j)
2. Scale:       s(f,j) = ( b(f,j) − min_g b(g,j) ) / ( max_g b(g,j) − min_g b(g,j) )
```

`raw` is that method's own score, and `g` runs over all eligible freelancers. If max equals min, `s(f,j)` is 0 for everyone. Item scores are never scaled directly.

ProofMatch is not min-max scaled. It never adds BM25 and cosine scores together. It combines **ranks**:

```text
RRF(i,j) = [ 1/(k + rank_bm25(i,j)) + 1/(k + rank_emb(i,j)) ] / [ 2/(k + 1) ]
```

- `k` is 60 by default. The only alternative tried on dev is 10.
- Ranks start at 1 among eligible items, and ties share a rank.
- An item with a BM25 score of 0 gets nothing from the BM25 part.
- Dividing by `2/(k+1)` makes "first in both lists" equal exactly 1.

### Step 3: the evidence gate

RRF always puts something first, even if nothing fits. A separate absolute check is needed:

- Take the person's best RRF item. The quote is its sentence with the highest cosine similarity to the requirement, copied word for word.
- If that similarity is at least `t`, the status is `portfolio_evidence_found` and the gate is 1.
- Otherwise the status is `no_evidence_found`, the gate is 0 and no quote is shown.
- `t` is the lowest value with at least 80% precision on 150 hand-labelled dev pairs, where at least 20 pairs score at or above it.

**If no value meets both conditions, the target was not achieved:**

- `t` becomes the value with the best F2 score (recall counts more than precision) that still has at least 20 pairs at or above it. (Changed on 27 December 2026, before any test run; see `decisions.md`.)
- Matches at or above `t` get the status `possible_evidence`. `portfolio_evidence_found` is not used anywhere.
- The gate affects only the display, not the ranking, because we don't trust it enough.
- `settings.json` records `precision_target_met: false`, the measured precision and the number of pairs. The results page and README state: "Evidence precision target of 80% was not achieved. Measured: X% on N pairs."

**If dev passes but the hand-judged test claims fall below 80%,** the live labels also switch to `possible_evidence` and the test figure is published. The ranking and settings stay frozen.

### Step 4: score each freelancer

```text
S(f) = Σ_j w_j · s(f,j) / Σ_j w_j        w = 1.0 for must, 0.4 for nice
```

Sort by `S(f)` and take the top five. ProofMatch ties use the score without the gate, then `id`. Other methods' ties use `id`.

### Dev-only choices

| Choice | Rule |
| --- | --- |
| `k` = 60 or 10 | Higher dev nDCG@5; a tie keeps 60 |
| Gate affects the ranking or only the display | Affects the ranking unless dev nDCG@5 is lower with it, or the 80% precision target was not met |
| Add the reranker (off by default) | Only if **all** hold: dev nDCG@5 rises by at least 0.02, it helps more briefs than it hurts, and Render stays under 450 MB and 3 seconds |

If added, `ms-marco-MiniLM-L-6-v2` reorders the top 8 RRF items per requirement and joins RRF as a third rank list, with the divisor becoming `3/(k+1)`. Items outside the top 8 get nothing from it. Its raw scores are never averaged in.

## 4. Evaluation

1. **Freeze** `k`, `t`, the gate, the reranker choice and the reader prompt. Log them in `docs/decisions.md`.
2. **Run** all four methods on every test brief, using Ali's hand-written fields and the same filters.
3. **Pool** the union of the four top-five lists for each brief: at most 20 people, usually fewer.
4. **Grade** everyone in every pool from 0 to 3, in shuffled order, with method, score and rank hidden. `evaluate.py` prints no results until all grades exist.
5. **Score.** nDCG uses gain `2^grade − 1`, with the ideal order taken from the pool. If a whole pool is graded 0, every method scores 0 on that brief and the brief is listed.
6. **Compare** ProofMatch with each baseline. The headline is against the **strongest baseline**: the one with the highest test nDCG@5, which is the hardest comparison for us.
7. **Report** each difference with a paired bootstrap 95% interval, plus briefs won, lost and tied.
8. **Judge claims:** Ali checks about 100 randomly chosen ProofMatch quotes, whether labelled found or possible. A second person grades five briefs, and we report how often they agree.

**Wording rule:** with 20 briefs the intervals are **exploratory**. The results page and README say "in this small test", never "significantly better" or "proven". If ProofMatch loses, that is published.

### Avoiding leakage

1. The dev/test split is fixed when the briefs are written and never changes.
2. Claude drafts profiles before seeing any test brief. Ali writes test briefs without looking at profiles.
3. Prompt examples, settings, the threshold and demo samples use dev briefs only. The reader prompt may also use the Hinglish validation fixture. The threshold script stops if given a test brief.
4. The threshold is also checked by leaving out one dev brief at a time, never by splitting pairs from the same brief.
5. Every test run is logged. Settings don't change after the first.
6. Reader accuracy is measured separately, so its mistakes don't blur the ranking comparison.

**Limits stated beside the results:** the same 80 synthetic profiles serve dev and test, only 20 test briefs, and mostly one grader.

## 5. Architecture

Brief text → reader (cached) → editable fields → filters → search → ranking → up to five people with quotes.

```text
app/      main.py  config.py  schemas.py  brief_reader.py  search.py  rank.py
          templates/  static/ (CSS, local copy of HTMX)
data/     profiles.json  decoys.json  briefs.json  hinglish_validation.json
          samples.json  settings.json  labels/
scripts/  build_index.py  label.py  check_hinglish.py  choose_threshold.py
          evaluate.py  benchmark.py
tests/    docs/ (plan, data-card, decisions)
Dockerfile  requirements.txt  requirements-dev.txt  .env.example  CLAUDE.md  README.md
```

- From phase 2, `build_index.py` writes one read-only SQLite file with profiles, items and vectors while the Docker image builds.
- The cache is a separate SQLite file keyed by a hash of text, model and prompt version. It holds parsed fields, not the full brief, and clears when the free host restarts.

### API

| Endpoint | In | Out | Phase |
| --- | --- | --- | --- |
| `POST /api/briefs/parse` | `{text}`, 10–2,000 characters | `Brief`; 422 bad input, 429 limit, 503 reader unavailable | 1 |
| `GET /api/health` | | `{status, reader_configured, peak_memory_mb}` | 1 |
| `POST /api/match` | `{brief, method}` | `{method, matches[], excluded_counts, notice?}` | 2 |
| `GET /api/freelancers/{id}` | | `Freelancer`, or 404 | 2 |

Pages and their HTMX fragments call the same functions.

### Reader and provider limits

- **No limit is assumed.** `LLM_MODEL`, `LLM_RPM`, `LLM_RPD`, `LLM_TPM`, `LLM_TIMEOUT_S`, `LLM_MAX_OUTPUT_TOKENS` and `VISITOR_PER_HOUR` are settings. Ali copies the model's figures from the Groq account page. A blank provider limit means no local cap, and the app relies on Groq's replies.
- **Local counters** are per model and reset on restart, so Groq's own response always has the final say.
- **On a 429:** read `retry-after`. If it is 3 seconds or less, wait and use the one retry. Otherwise show the manual form and make no calls until that time passes (60 seconds if the header is missing).
- **Strict structured output** is used only for models listed in `config.py` as supporting it, checked against Groq's docs in phase 1. Other models get plain JSON mode with the schema in the prompt.
- **Every response** passes Pydantic validation, including strict and cached ones.
- **One retry in total** per request, whatever the cause.

## 6. What the page says

- Status labels: **"Portfolio evidence found"**, **"Possible evidence — confidence threshold not met"** and **"No evidence found"**
- Card summary: "Portfolio evidence for 5 of 6 requirements", or "Possible evidence for 5 of 6 requirements" if the target was not met. Possible evidence has its own neutral style, not the "found" one.
- Above every shortlist: "Evidence comes from freelancers' own portfolio descriptions. ProofMatch has not independently verified these skills."
- Synthetic profiles carry a "Synthetic profile" label.
- Under the brief box: "Your text is sent to an AI provider. Leave out private details."
- The words "proven" and "verified" never describe a freelancer.

## 7. Failure cases

| Case | What the user sees |
| --- | --- |
| LLM down, slow, bad output, or no key | An empty form to fill in by hand, with their text kept |
| Provider or visitor limit reached | The same form, with a short reason |
| Requirement not in English | The field is highlighted with a request for English |
| Nonsense, empty or very long input | A short message and a sample brief; no matching |
| Category is `other` | "We only cover four categories", with a choice |
| Filters remove everyone | Which filter removed people, and what to relax |
| Fewer than five people left | Show fewer and say so; never pad |
| No found or possible evidence for anyone | A "no strong match" banner above the list |
| Instructions hidden in a brief | Output is limited to fixed fields, the page escapes all text, and the LLM can't rank |

## 8. Five phases

### Phase 1: live skeleton
**Needs nothing from later phases.** No profiles, matching, embedding model or reranker.

- **Tasks:** Python 3.12 environment, settings, brief schema, reader with cache, limits and 429 handling, English check, brief page with one sample (the café brief), editable fields, manual form, health check, Dockerfile
- **Files:** `main.py`, `config.py`, `schemas.py`, `brief_reader.py`, templates, CSS, `Dockerfile`, both requirements files, `.env.example`, `CLAUDE.md`, tests
- **Page ends at:** a checked, editable brief and "Matching is being built". No fake shortlist.
- **Tests (LLM faked):** valid, invalid and cached replies; strict and plain JSON modes; short and long 429s; timeout; no key; input limits; visitor limit; code-switched Hinglish cases; original text unchanged; output and communication languages kept apart
- **Done when:** `pytest` passes; without a key the manual form works; with a key the café brief on the public URL gives ₹6,000, 14 days, and Hindi and English as output languages, with every requirement in English
- **By hand:** put a Groq key and limits in `.env`; commit and push; create the Render service and add the same settings; then write the 10 dev briefs with correct fields

### Phase 2: data, matching, measurement
- **Tasks:** Hinglish validation check first, then 80 profiles, index, filters, three baselines, then hybrid RRF without the gate, metrics, labelling tool, plain shortlist. **Last:** the memory and speed benchmark on Render.
- **Benchmark:** the real pipeline on dev briefs, with and without 48 reranks (6 requirements × 8 items)
- **Tests:** each formula on a small hand-worked example, best item taken before scaling, scaling when all scores are equal, profile counts and unique IDs, filters, deadline and city never change the ranking, decoy IDs never reach `app/`
- **Done when:** `python scripts/evaluate.py --split dev` prints all four methods, and Render's memory and timing are recorded
- **By hand:** edit profiles (3 h), write 20 test briefs (2 h), grade dev pools (1 h), write and label the Hinglish fixture, then judge the output (1 h), deploy the benchmark

| Benchmark result | Decision |
| --- | --- |
| Fits with the reranker | Try the reranker in phase 3 |
| Fits only without it | Drop the reranker |
| Embeddings alone don't fit | Stop and decide on hosting with Ali |

### Phase 3: evidence and the real test
- **Tasks:** quotes, threshold and gate, dev-only choices, freeze, test run
- **Tests:** every quote is an exact part of its work item; below the threshold gives `no_evidence_found`; when the precision target is missed, no match is ever labelled `portfolio_evidence_found`; the threshold script rejects test briefs; no results while grades are missing
- **Done when:** `python scripts/evaluate.py --split test` prints four methods, the strongest baseline, and ProofMatch's difference from it
- **By hand:** label 150 dev pairs (45 min), grade any new dev people, grade all test pools (2.5 h), judge 100 claims (30 min), read 20 bad matches, find a second grader

### Phase 4: make it a product
- **Tasks:** phone-first styling, shortlist cards, method switch, detail page with highlighted quotes, results page with two failures, three sample briefs from dev, saved from real output
- **Tests:** each failure case renders; the evidence notice appears on every shortlist; results come from the evaluation output, not typed in
- **Done when:** paste, edit, shortlist, switch method and see a gap, all on a phone at the live URL
- **By hand:** watch two people use it without help; choose the two failures to show

### Phase 5: prove it and send it
- **Tasks:** README, data card, decisions, final fixes
- **Tests:** full suite, plus setup from a fresh copy in four commands or fewer
- **Done when:** a fresh copy runs from the README, and the live link works on mobile data in a private window
- **By hand:** record the 90-second video, rehearse every file, send the link

## 9. Remaining risks and what to cut

| Risk | Response |
| --- | --- |
| Free hosting may be too small or slow even for embeddings, and we learn this in phase 2 | Benchmark before any phase 3 work; hosting is Ali's decision |
| The category filter leaves 24 people per brief, fewer after budget and language, so methods may score alike | Report the pool size; don't cut below 80 profiles |
| `bge-small` similarities sit close together, so one threshold may be unreliable | Report evidence precision openly; prefer "no evidence found" when unsure |
| The LLM may translate wrongly in fluent English, which the code can't detect | Show the client's phrase beside each field; Ali judges the Hinglish validation fixture |
| Strict filters depend on the reader getting category and budget right | Client can edit both before matching; the page says which filter removed people |
| The hybrid may not beat the strongest baseline | Publish it and explain the failures |
| About 12 hours of hand work slips | Start briefs and profile edits as soon as phase 1 ends |
| First visitor waits about a minute for the free host to wake | Wake it before sharing; video backup |

**Cut in this order:** reranker, detail page, second grader, 20 test briefs down to 10 (decided before seeing any results). **Never cut:** evaluation, visible gaps, deployment.

## 10. Verification for phase 1 (once approved separately)

1. `pytest` passes with no network and no key.
2. Run the app locally and check it in the browser at phone and desktop size, first without a key.
3. With Ali's key, paste the café brief and compare it with the "done when" line.
4. After Ali deploys, repeat step 3 on the public URL and check `/api/health`.
