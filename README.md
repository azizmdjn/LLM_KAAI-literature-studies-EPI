# Token Economics Demo — EPI Analysis

A runnable proof-of-concept for a university seminar on **token economics in LLM inference**,
implementing the **Economical Prompting Index (EPI)** from McDonald et al. (2025):

```
EPI(A, C, T) = A × exp(−C × T)
```

| Symbol | Meaning |
|--------|---------|
| A | Accuracy on the sample (0–1) |
| T | Average total tokens per question |
| C | Cost-concern factor (0 → 0.002) |

The demo compares seven inference strategies on a sample of grade-school math word problems
(GSM8K), recording accuracy and token usage, then plots EPI curves for each strategy.

---

## Project structure

```
.
├── data.py          — loads 20-25 GSM8K problems (HuggingFace or hardcoded fallback)
├── strategies.py    — seven inference strategies (see table below)
├── epi.py           — EPI formula + CSV table + matplotlib charts
├── main.py          — end-to-end runner
├── requirements.txt
├── .env.example
├── debug_cascade_light.py  — standalone diagnostic (why cascade_light never escalated)
├── debug_extraction.py     — standalone diagnostic (extraction-bug vs reasoning-error replay)
└── output/          — created at runtime; example results checked in for reference
    ├── raw_results.csv
    ├── epi_table.csv
    ├── epi_comparison_full.png
    ├── epi_comparison_cascade_focus.png
    ├── standard_vs_constrained.csv
    └── standard_vs_constrained.png
```

---

## Setup

### 1. Copy and fill in environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-...          # required
LANGSMITH_TRACING=true         # optional — enables LangSmith tracing
LANGSMITH_API_KEY=lsv2_...     # optional — your LangSmith API key
LANGSMITH_PROJECT=epi-demo     # optional — LangSmith project name
```

If you do **not** want LangSmith tracing, simply omit those variables (or set
`LANGSMITH_TRACING=false`). `.env` is gitignored — never commit it.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Tested with **Python 3.14.6**; dependency versions in `requirements.txt` are pinned to
exactly what this codebase was developed and validated against.

---

## Run

```bash
# Quick smoke-test (5 questions, ~1 min, a few cents)
python main.py 5

# Standard run (20 questions, ~10-15 min, several dollars — self_consistency and the
# cascades issue multiple gpt-4o-mini/gpt-4o calls per question)
python main.py 20

# Full run (25 questions, hard cap)
python main.py 25
```

---

## Reproducibility notes

- **All cheap-tier and strong-tier calls use `temperature=0.0`.** This is *not* a
  guarantee of bit-identical output across runs — OpenAI does not promise exact
  reproducibility at temperature=0 (a consequence of floating-point non-associativity
  under batched GPU inference). In practice this codebase observed the model sampling a
  genuinely different intermediate expression/answer for the same question across
  separate runs on a handful of occasions. Expect run-to-run agreement on the large
  majority of questions, not all of them — this is a property of the underlying API, not
  a bug in this code.
- **`data.py` prefers the live HuggingFace `openai/gsm8k` test split** over its own
  hardcoded fallback list. The specific 20 questions used therefore depend on that
  split's ordering being stable over time; if HuggingFace is unreachable, the run falls
  back to the hardcoded list in `data.py`, which will change *which* 20 questions are
  used (though not the pipeline's correctness).
- **Costs real money.** Self-consistency (k=5) and both cascades make multiple
  `gpt-4o`-tier calls per question; a 20-question run typically costs a few dollars
  depending on cascade escalation rates.
- `output/` is checked into this repo with one example run's results (plots, CSVs) so
  the analysis can be reviewed without needing an API key or spending anything —
  re-running `main.py` will overwrite these with a fresh (not necessarily identical) run.

---

## Output files

| File | Contents |
|------|---------|
| `output/raw_results.csv` | Per-(strategy, question) row: `question_id`, `strategy`, `correct`, `total_tokens`, `predicted`, `ground_truth`, `escalated`, `retries`, `matched`, `input_tokens`, `output_tokens`, `expression`, `cheap_answer`. Columns not applicable to a given strategy are blank/NA. |
| `output/epi_table.csv` | Per-strategy: accuracy, avg_tokens, EPI for each of the 5 C values |
| `output/epi_comparison_full.png` | Line chart, all 7 strategies: x = C, y = EPI |
| `output/epi_comparison_cascade_focus.png` | Line chart: CoT vs both cascades |
| `output/standard_vs_constrained.csv` / `.png` | Accuracy/token comparison, standard vs constrained |

---

## Inference strategies

| # | Name | Description | Model(s) |
|---|------|-------------|----------|
| 1 | `standard` | Direct answer in one call | gpt-4o-mini |
| 2 | `cot` | Chain-of-thought, one call | gpt-4o-mini |
| 3 | `self_consistency` | 5 CoT samples → majority vote | gpt-4o-mini |
| 4 | `cascade_light` | CoT → 3-sample confidence check → escalate if disagreement | gpt-4o-mini + gpt-4o |
| 5 | `cascade_strong` | Single CoT call with logprobs → escalate if confidence < threshold | gpt-4o-mini + gpt-4o |
| 6 | `constrained` | Direct answer, decode-time constrained to `{"answer": N}` via structured outputs (json_schema strict mode) — approximates an LMQL-style output-format constraint | gpt-4o-mini-2024-07-18 |
| 7 | `verified` | CoT + self-reported arithmetic expression; escalates only if executing the expression disagrees with the model's own stated answer (never on confidence) | gpt-4o-mini + gpt-4o |

`constrained` and `verified` pin exact dated model snapshots
(`gpt-4o-mini-2024-07-18`); the other five use the bare `gpt-4o-mini`/`gpt-4o` aliases,
which resolved to those same snapshots at the time this codebase's results were
recorded.

---

## LangSmith tracing

When tracing is enabled, each question–strategy pair shows up as a top-level run in
LangSmith. The cascade and verified strategies produce nested child runs (e.g.
`cascade_light_step1_cheap_cot`, `verified_escalate_split`), making escalation behavior
visible in the LangSmith UI.
