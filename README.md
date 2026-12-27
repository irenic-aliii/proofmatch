# ProofMatch

ProofMatch shortlists freelancers for a client's brief using what their portfolios say, with no ratings needed.

**Live demo:** https://proofmatch-2pwe.onrender.com (free hosting, so the first visit can take about a minute)

A project by Ali ([irenic-aliii](https://github.com/irenic-aliii)).

## The problem

New marketplaces and new freelancers have no ratings to rank on. Matching on skill tags rewards whoever lists the most
keywords. ProofMatch looks for a line in the portfolio for each thing the client asked for. When nothing
comes close, it says so.

## Results

**Not evaluated yet.** The test compares four methods on 20 held-out briefs, graded blind by an LLM judge that is not shown
which method picked whom: skill tags, BM25, embeddings and ProofMatch. The results go here whether or not ProofMatch wins.

## How it works

Brief text → LLM reader → editable fields → filters → search → ranking → up to five people with quotes.

1. **Read.** An LLM turns an English or Hinglish brief into fixed fields, which the client can edit. Without an API key,
   or if the provider fails, the client fills in the same form by hand.
2. **Filter.** Category, total budget and stated communication languages. The page says how many people each one removed.
3. **Rank.** For each requirement, BM25 and embedding search each rank the work items, and the two ranks are combined
   with Reciprocal Rank Fusion.
4. **Quote.** The closest sentence is copied word for word from the person's best work item.

**The LLM never ranks, scores or picks anyone.** Ranking is ordinary Python that gives the same answer every time and can
be tested. There are no college or rating fields, and city is only displayed.

## What is synthetic

**All 80 freelancers are invented** and labelled "Synthetic profile" on the page. 16 of them are decoys with long skill
lists and little matching work, to test whether keyword stuffing pays off. See the [data card](docs/data-card.md).

## Known limits

- **Quotes can be weak.** Similarity finds text on the same topic better than text that supports a requirement: on 150
  labelled development pairs, the cut-off in use finds 13 of the 14 good quotes, but only 22% of what it lets through is
  good, against a goal of 80%. So quotes are only ever shown as "possible evidence", and anything below the cut-off as "no
  evidence found".
- **Portfolio text is self-reported.** ProofMatch has not checked anybody's skills.
- **The test is small:** 20 synthetic briefs, one synthetic set of people and LLM-judged grades. It compares methods with
  each other and does not show what real clients would choose. See the [data card](docs/data-card.md).
- **Not measured yet:** reader accuracy, and memory and speed on the hosting service. The reader has only been tried live
  on a handful of briefs, which it was partly tuned on.
- **Free AI limits:** at about 2,500 tokens per brief, Groq's free limits allow roughly three new briefs a minute. Past
  that, visitors get the manual form.

## Decisions

- **No vector database:** there are 240 work items, so comparing against all of them takes milliseconds. Worth adding
  when a full scan becomes slow.
- **No LangChain or LangGraph:** there is one LLM step, with at most one retry, and no branching. Worth adding if there were several dependent steps.
- **No trained ranking model:** there is no hiring data to learn from.

More in [decisions](docs/decisions.md) and the [plan](docs/plan.md).

## Run it

Needs Python 3.12. The third command downloads the embedding model, about 65 MB.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/build_index.py
.venv/bin/python -m uvicorn app.main:app
```

Open http://localhost:8000. To turn on automatic reading, copy `.env.example` to `.env`, add a Groq key and restart.
Brief text is then sent to Groq.

Tests: `.venv/bin/python -m pytest`. They fake the AI models, so they need no key or network.

## Evaluation steps

The order matters. The first test command locks the briefs, profiles, settings and reader prompt. The files to write by
hand are described in [file formats](docs/file-formats.md). After any edit to `data/profiles.json`, run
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

---

An independent prototype, not affiliated with GigsForMe or any other marketplace.
