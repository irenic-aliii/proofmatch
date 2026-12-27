# ProofMatch

[![tests](https://github.com/irenic-aliii/proofmatch/actions/workflows/tests.yml/badge.svg)](https://github.com/irenic-aliii/proofmatch/actions/workflows/tests.yml)

**Find freelancers by the work they describe, not the keywords they list.**

Paste a project brief in English or Hinglish. ProofMatch shortlists up to five freelancers, quotes the portfolio line
closest to each requirement, and says so when it finds nothing.

**[Try the live demo](https://proofmatch-2pwe.onrender.com)** (free hosting, so the first visit can take about a minute)

![A shortlist with a quoted portfolio line beside each requirement](docs/screenshots/shortlist.png)

## The problem

A new marketplace has no ratings, and neither does a beginner. The usual fallback is matching on skill tags, which rewards
whoever lists the most of them.

The test data includes 16 decoy profiles that list 15 or more skills over unrelated work. On the 10 development briefs,
skill-tag matching put an average of 2.3 decoys in its top five.

## How it works

```mermaid
flowchart LR
    A[Client brief] --> B[LLM reader]
    B --> C[Editable fields]
    C --> D[Filters: category, budget, language]
    D --> E[BM25 keyword search]
    D --> F[Embedding search]
    E --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H[Up to five people, with quotes and gaps]
```

- **The LLM reads and never ranks.** It fills in fixed fields that the client can correct. Ranking is plain Python: the same
  input gives the same order, and every step can be tested.
- **Quotes are copied, never generated.** Each one is an exact sentence from the person's portfolio.
- **It works without AI.** If the provider is down or over its limit, the client fills in the same form by hand.

## Results so far

Development set: 10 briefs, 80 synthetic profiles, grades from a blind LLM judge.

| Method | nDCG@5 | Precision@3 | Decoys in top 5 |
| --- | --- | --- | --- |
| Skill tags | 0.553 | 0.167 | 2.30 |
| Embeddings | 0.804 | 0.500 | 0.80 |
| BM25 | 0.842 | 0.467 | 0.40 |
| **ProofMatch** | **0.913** | **0.533** | 0.60 |

**These numbers flatter ProofMatch,** because its one setting was chosen on the same 10 briefs. Against BM25 it won 3, lost
3 and tied 4, so there is no clear winner yet. A locked test on 20 held-out briefs comes next, and its result will be
published whether or not ProofMatch wins.

### What did not work

- **Similarity is weak evidence.** On 150 labelled pairs, only 22% of the quotes above the cut-off really supported their
  requirement, against a goal of 80%. So the app says "possible evidence" and keeps this check out of the ranking. The next
  thing to try is a model trained to judge whether one sentence supports another.
- **Decoys still get through.** ProofMatch averages 0.6 per shortlist, against a goal of 0.25.

## Design decisions

| Decision | Why | When to change it |
| --- | --- | --- |
| No vector database | 240 work items; comparing with all of them takes milliseconds | When a full scan gets slow |
| No LangChain or LangGraph | One LLM step and no branching | With several dependent LLM steps |
| No trained ranking model | There is no hiring data to learn from | Once real hires exist |
| Combine ranks, not scores | BM25 and cosine scores are on different scales | If a tuned blend wins on held-out data |

The first test command locks the briefs, profiles, settings and prompt, so nothing can be retuned after seeing a test
result. The steps are in [evaluation](docs/evaluation.md). More in the [decision log](docs/decisions.md) and [plan](docs/plan.md).

## Limits

- All 80 freelancers are synthetic, and so are the briefs. The [data card](docs/data-card.md) says how they were made.
- The results compare methods with each other. They do not show what real clients would choose.
- Portfolio text is self-reported, and nobody's skills have been checked.
- Groq's free limits allow about three new briefs a minute.

## Run it

Needs Python 3.12. The third command downloads the embedding model, about 65 MB.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/build_index.py
.venv/bin/python -m uvicorn app.main:app
```

Open http://localhost:8000. For automatic reading, copy `.env.example` to `.env`, add a Groq key and restart. Brief text is
then sent to Groq.

Run the tests with `.venv/bin/python -m pytest`. They fake the AI models, so they need no key or network.

**Stack:** Python, FastAPI, Pydantic, HTMX, SQLite, FastEmbed (`bge-small-en-v1.5`), Groq (`gpt-oss-20b`), Docker, Render.

```text
app/       pages, API, brief reader, search and ranking
data/      profiles, briefs, labels and settings
scripts/   index building, labelling, evaluation and benchmark
tests/     unit and page tests
docs/      plan, decisions, data card, judge instructions and evaluation steps
```

---

A project by Ali ([irenic-aliii](https://github.com/irenic-aliii)). Not affiliated with GigsForMe or any other marketplace.
