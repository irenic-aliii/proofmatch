# Judge instructions

The grades and evidence labels come from an LLM judge (Claude). `scripts/judge.py` exports only what `label.py` shows on
screen, and each job goes to a separate agent told to open nothing else. The judge is not told the method, rank, score,
similarity or who is a decoy. Each answer is one pass, made by reading, not by a scoring script.

## Grades (0 to 3)

> 3 = the portfolio supports nearly every must-have. 2 = worth contacting: clear, relevant evidence for the core of the
> job, with some gaps. 1 = related work only: same broad field, but little evidence for this job. 0 = not suitable.
> Judge only what the text says was done. Vague claims without specifics are weak evidence. Requirements that no portfolio
> could show, such as the exact number of pieces, need only comparable work. Nice-to-haves can tip a close call. Use the
> whole scale and be consistent for the same brief.

## Evidence (0 or 1)

> Answer 1 if the quote shows work that supports what the client wants, otherwise 0. The work item is context for
> understanding the quote, but the quote itself must carry the support. Same general topic is not enough. A different
> language, format or skill from the one asked for is 0. For a style or a "do not" requirement, the quote must actually
> speak to it.

## Known weak spots

- The judge and the author of the profiles and briefs are the same kind of model.
- On dev, 21 of 77 grades and 14 of 150 evidence labels felt borderline to the judge.
- Style and "do not" requirements rarely have a quote that speaks to them, so nearly all of those labels are 0.
