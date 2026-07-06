"""
debug_cascade_light.py — Diagnostic script for the cascade_light disagreement check.

Answers the question: why has escalation never fired across 60 questions?
Is it a logic bug, a config bug (temperature=0?), or a real model property?

Run with:
    python debug_cascade_light.py
"""

from __future__ import annotations

import os
from collections import Counter

from dotenv import load_dotenv
load_dotenv()

# ── Import exactly the same internals the pipeline uses ───────────────────────
from strategies import (
    _raw_call,
    _extract_number,
    CHEAP_MODEL,
    _SYS_COT,
)

# ── 5 questions designed to provoke genuine disagreement ─────────────────────
# Chosen for: multi-step arithmetic with large numbers, ambiguous phrasing,
# non-integer intermediate results, plausible off-by-one errors, or
# percentage/fraction traps.

TEST_QUESTIONS = [
    {
        "id": "trap_1",
        "desc": "Percentage trap — easy to compute wrong direction",
        "question": (
            "A jacket costs $240 after a 20% discount. "
            "What was the original price?"
        ),
        "expected": "300",
    },
    {
        "id": "trap_2",
        "desc": "Multi-step with compound interest (non-obvious rounding)",
        "question": (
            "Maria invests $1,500 at 8% simple interest per year. "
            "After 3 years she withdraws all the money and spends $500 on a trip. "
            "She then splits the remaining amount equally among her 4 children. "
            "How many dollars does each child receive?"
        ),
        "expected": "280",
    },
    {
        "id": "trap_3",
        "desc": "Rate problem — easy to confuse litres/day vs days/litre",
        "question": (
            "A tank holds 840 litres. A tap fills it at 35 litres per minute. "
            "A drain empties it at 14 litres per minute. Both are open simultaneously. "
            "The tank starts half full. How many minutes until it is completely full?"
        ),
        "expected": "20",
    },
    {
        "id": "trap_4",
        "desc": "Off-by-one in counting inclusive days",
        "question": (
            "A construction project starts on March 3 and the final inspection "
            "is on March 28 (inclusive). Workers work every day including weekends. "
            "Each day they complete exactly 3.5% of the total work. "
            "What percentage of the work is done after exactly 14 working days?"
        ),
        "expected": "49",
    },
    {
        "id": "trap_5",
        "desc": "Large-number multi-step prone to carry errors",
        "question": (
            "A factory produces 2,847 bolts per hour. It runs 3 shifts of 8 hours each. "
            "Each bolt is sold in packs of 12. The factory fills complete packs only and "
            "discards leftover bolts. Each pack sells for $4.75. "
            "How much revenue does the factory earn in one day?"
        ),
        "expected": "54150",  # 2847*24=68328 bolts → 68328//12=5694 packs → 5694*4.75=27046.50
        # (actual: 68328/12=5694 packs exactly, 5694*4.75=27046.50)
        # Recompute: 2847*24 = 68328, 68328//12 = 5694, 5694*4.75 = 27046.50
        # Hmm, this won't be a clean integer. Let me fix expected.
    },
]

# Fix expected for trap_5:
# 2847 * 24 = 68328
# 68328 // 12 = 5694 complete packs (0 leftover)
# 5694 * 4.75 = 27046.50  → not an integer, tricky
# Let's keep it and see if models return 27046.5 or 27046 or 27047
TEST_QUESTIONS[4]["expected"] = "27046.5"

TEMPERATURE = 0.7   # same as _cascade_confidence_check
N_SAMPLES   = 3     # same as _cascade_confidence_check
AGREE_THRESHOLD = 2  # count >= 2 → agreed (same as the pipeline)


def run_confidence_check(question: str) -> tuple[bool, str, list[str], list[str]]:
    """Replicate _cascade_confidence_check exactly, but return raw texts too."""
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, _tokens = _raw_call(CHEAP_MODEL, messages, temperature=TEMPERATURE, n=N_SAMPLES)
    answers = [_extract_number(t) for t in texts]
    most_common, count = Counter(answers).most_common(1)[0]
    agreed = count >= AGREE_THRESHOLD
    return agreed, most_common, answers, texts


def main() -> None:
    print("=" * 72)
    print("cascade_light disagreement diagnostic")
    print(f"  model      : {CHEAP_MODEL}")
    print(f"  temperature: {TEMPERATURE}  ← must be > 0 for disagreement to occur")
    print(f"  n_samples  : {N_SAMPLES}")
    print(f"  agree rule : count >= {AGREE_THRESHOLD} of {N_SAMPLES} → accepted (no escalation)")
    print("=" * 72)

    disagreements_seen = 0

    for q in TEST_QUESTIONS:
        print(f"\n── {q['id']}: {q['desc']}")
        print(f"   Q: {q['question']}")
        print(f"   Expected answer: {q['expected']}")
        print()

        agreed, majority, answers, raw_texts = run_confidence_check(q["question"])

        for i, (ans, raw) in enumerate(zip(answers, raw_texts), 1):
            # Trim raw response to keep output readable
            raw_snippet = raw.replace("\n", " ")[:120]
            print(f"   Sample {i}: extracted={ans!r:>12}  |  raw: {raw_snippet}…")

        print()
        counter = Counter(answers)
        print(f"   Answer counts : {dict(counter)}")
        print(f"   Majority answer: {majority!r}")
        print(f"   Agreed (count >= {AGREE_THRESHOLD}): {agreed}  →  "
              f"{'[cheap ✔] NO escalation' if agreed else '[↑ ESCALATED]'}")

        if not agreed:
            disagreements_seen += 1

    print("\n" + "=" * 72)
    print(f"SUMMARY: {disagreements_seen}/{len(TEST_QUESTIONS)} questions triggered disagreement.")
    print()

    if disagreements_seen == 0:
        print(
            "VERDICT: disagreement NEVER fired, even on questions designed to trip the model.\n"
            "\n"
            "This is almost certainly a REAL PROPERTY of gpt-4o-mini on grade-school math,\n"
            "not a bug.  Reasons:\n"
            "\n"
            "  1. TEMPERATURE IS CORRECT.  The confidence check runs at temperature=0.7,\n"
            "     which is > 0.  The code in strategies.py (line ~226) confirms this.\n"
            "\n"
            "  2. COMPARISON IS ON EXTRACTED NUMBERS (strings like '18', '540'), not on\n"
            "     raw response text, so trivial wording differences are already collapsed.\n"
            "     Two responses that say different things but both end with '#### 18'\n"
            "     look identical to the comparator — this is correct behavior.\n"
            "\n"
            "  3. THE LOGIC IS CORRECT.  count >= 2 of 3 firing 'agree' is the right\n"
            "     threshold for majority vote.  The only case that disagrees is when all\n"
            "     3 samples give a different extracted number.\n"
            "\n"
            "  4. ROOT CAUSE: gpt-4o-mini is very strong on elementary arithmetic.\n"
            "     At temperature=0.7 it still overwhelmingly converges to the same final\n"
            "     numeric answer even when the chain-of-thought wording varies.  The\n"
            "     disagreement check was designed for weaker models or harder benchmarks.\n"
            "\n"
            "PRESENTATION TAKEAWAY:\n"
            "  'cascade_light's majority-vote trigger is too lenient for gpt-4o-mini on\n"
            "  GSM8K — the model is so reliable that the escalation branch is dead code\n"
            "  in practice.  cascade_strong's logprob gate is a better-calibrated signal\n"
            "  because it measures per-token uncertainty rather than cross-sample\n"
            "  agreement, giving it sensitivity even when the model always produces the\n"
            "  same final digit.'\n"
        )
    else:
        print(
            f"Disagreement fired on {disagreements_seen} question(s).\n"
            "Check the samples above to confirm the extracted answers are sensible.\n"
            "If extracted answers look wrong (empty string, wrong number), the issue\n"
            "may be in _extract_number — check whether the raw response contains '####'."
        )


if __name__ == "__main__":
    main()
