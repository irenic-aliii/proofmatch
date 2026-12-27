# Evaluation file formats

Where the current files came from is in the [data card](data-card.md).

Every example here is fake and only shows the shape. Do not use them as data.

## `data/briefs.json`

10 briefs with `"split": "dev"` and 20 with `"split": "test"`. Write the fields as a perfect reader would.

- `language` is `english` or `hinglish`.
- `category` is `video_editing`, `graphic_design`, `web_development` or `content_writing`.
- `kind` is `must` or `nice`. `skill_tags` come from the list in `app/schemas.py`.
- `source_text` is the exact phrase from the brief, or `null`. Use `null` for a budget or deadline that is not stated.

```json
[
  {
    "id": "d01",
    "split": "dev",
    "language": "english",
    "original_text": "FAKE EXAMPLE: I need a logo for my toy shop. Budget 5000, in 10 days. Print experience is a plus.",
    "is_brief": true,
    "category": "graphic_design",
    "budget_total_inr": 5000,
    "communication_languages": [],
    "output_languages": [],
    "deadline_days": 10,
    "deliverables": ["Logo"],
    "missing": ["Preferred colours"],
    "requirements": [
      {"text_en": "Logo for a toy shop", "source_text": "logo for my toy shop", "kind": "must", "skill_tags": ["logo-design"]},
      {"text_en": "Print experience", "source_text": "Print experience", "kind": "nice", "skill_tags": ["print-design"]}
    ]
  }
]
```

## `data/hinglish_validation.json`

At least 20 examples, with at least 4 of each `type`: `negation`, `code-switching`, `amounts`, `deliverables` and
`ambiguity`. Write the expected results before seeing any reader output.

```json
[
  {
    "id": "h01",
    "type": "negation",
    "text": "FAKE EXAMPLE: poster mein zyada text nahi chahiye",
    "expected": {
      "meaning": "The poster should not have much text",
      "kind": "must",
      "amount": null,
      "count": null,
      "languages": [],
      "missing": []
    }
  }
]
```

## `data/failures.json`

The two bad matches to show on the results page, chosen after the test run.

```json
[
  {"brief_id": "t01", "note": "FAKE EXAMPLE: what the client asked for, who was ranked first, and why that was wrong."}
]
```
