"""
debug_extraction.py — Full-text replay of cascade_strong calls for
question_ids 2, 7, and 12.

Prints:
  • The full question text
  • The complete raw response from the cheap-tier (gpt-4o-mini) CoT call
  • The complete raw response from the strong-tier (gpt-4o) CoT call
  • A step-by-step trace of _extract_number on each response
  • Final verdict: extraction bug or genuine reasoning error?

Usage:
    python debug_extraction.py
"""

from __future__ import annotations

import re
from dotenv import load_dotenv
load_dotenv()

from data import load_sample
from strategies import (
    _get_client,
    _SYS_COT,
    CHEAP_MODEL,
    STRONG_MODEL,
    _extract_number,
)

TARGET_IDS  = {2, 7, 12}
MAX_TOKENS  = 1024


# ---------------------------------------------------------------------------
# Verbose extraction tracer — same regex as _extract_number, but narrated
# ---------------------------------------------------------------------------

def trace_extraction(text: str, label: str) -> str:
    """Run _extract_number with step-by-step narration; return extracted value."""
    print(f"  ┌─ extraction trace ({label}) ─────────────────────────────────")

    if "####" in text:
        after_marker = text.split("####")[-1].strip()
        print(f"  │  '####' found. Text after last marker: {after_marker[:120]!r}")
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", after_marker)
        print(f"  │  Numbers found after marker: {nums}")
        if nums:
            result = nums[0].replace(",", "")
            print(f"  │  → taking FIRST match: {result!r}")
            print(f"  └────────────────────────────────────────────────────────────")
            return result
        else:
            print(f"  │  No numbers after marker — falling back to whole-text scan")
    else:
        print(f"  │  No '####' marker in response — scanning whole text")

    # Fallback: last number in entire text
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", cleaned)
    print(f"  │  All numbers in text (last 10): {nums[-10:] if len(nums) > 10 else nums}")
    result = nums[-1] if nums else ""
    print(f"  │  → taking LAST match: {result!r}")
    print(f"  └────────────────────────────────────────────────────────────")
    return result


# ---------------------------------------------------------------------------
# Direct API call (no @traceable wrapping — we want raw access)
# ---------------------------------------------------------------------------

def call_model(model: str, question: str) -> tuple[str, int]:
    """Single CoT call → (raw_text, total_tokens)."""
    response = _get_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYS_COT},
            {"role": "user",   "content": question},
        ],
        temperature=0.0,
        max_tokens=MAX_TOKENS,
    )
    text   = response.choices[0].message.content or ""
    tokens = response.usage.prompt_tokens + response.usage.completion_tokens
    return text, tokens


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    questions = load_sample(25)
    target_qs = [q for q in questions if q["id"] in TARGET_IDS]

    if not target_qs:
        print("None of the target question_ids were found in the loaded sample.")
        print("If you're using the fallback list, add the relevant ids to TARGET_IDS.")
        return

    for q in target_qs:
        qid   = q["id"]
        truth = q["answer"]

        banner = f" Q{qid} — ground truth: {truth} "
        print(f"\n{'═' * 72}")
        print(f"{'═' * ((72 - len(banner)) // 2)}{banner}{'═' * ((72 - len(banner) + 1) // 2)}")
        print(f"{'═' * 72}")
        print(f"\nQUESTION:\n  {q['question']}\n")

        # ── Cheap-tier call ───────────────────────────────────────────────
        print(f"── CHEAP TIER  ({CHEAP_MODEL}, temp=0.0) {'─' * 30}")
        cheap_text, cheap_tokens = call_model(CHEAP_MODEL, q["question"])
        print(f"\n[FULL RAW RESPONSE — {cheap_tokens} tokens]\n")
        print(cheap_text)
        print()
        cheap_extracted = trace_extraction(cheap_text, "cheap tier")
        cheap_correct   = cheap_extracted == truth or (
            _float_eq(cheap_extracted, truth)
        )
        print(f"  Extracted: {cheap_extracted!r}   Ground truth: {truth!r}   "
              f"Correct: {'✓' if cheap_correct else '✗'}\n")

        # ── Strong-tier call (simulating escalation) ─────────────────────
        print(f"── STRONG TIER ({STRONG_MODEL}, temp=0.0)  [simulated escalation] {'─' * 12}")
        strong_text, strong_tokens = call_model(STRONG_MODEL, q["question"])
        print(f"\n[FULL RAW RESPONSE — {strong_tokens} tokens]\n")
        print(strong_text)
        print()
        strong_extracted = trace_extraction(strong_text, "strong tier")
        strong_correct   = strong_extracted == truth or (
            _float_eq(strong_extracted, truth)
        )
        print(f"  Extracted: {strong_extracted!r}   Ground truth: {truth!r}   "
              f"Correct: {'✓' if strong_correct else '✗'}\n")

        # ── Verdict ───────────────────────────────────────────────────────
        print(f"── VERDICT {'─' * 62}")
        _verdict(qid, truth, cheap_text, cheap_extracted, strong_text, strong_extracted)
        print()


def _float_eq(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 0.5
    except ValueError:
        return False


def _verdict(
    qid: int,
    truth: str,
    cheap_text: str,
    cheap_extracted: str,
    strong_text: str,
    strong_extracted: str,
) -> None:
    """Print a plain-English diagnosis comparing extraction vs model reasoning."""

    # Check whether the extracted number literally appears in the response
    # in a '#### <number>' context (i.e. it was the model's stated answer)
    def is_stated_as_final(text: str, number: str) -> bool:
        """Return True if <number> appears after a '####' marker in <text>."""
        if "####" not in text:
            return False
        after = text.split("####")[-1].strip()
        nums  = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", after)
        return bool(nums) and nums[0].replace(",", "") == number

    cheap_stated  = is_stated_as_final(cheap_text,  cheap_extracted)
    strong_stated = is_stated_as_final(strong_text, strong_extracted)

    print(f"\n  Q{qid} summary:")
    print(f"    Cheap  ({CHEAP_MODEL}) stated  {cheap_extracted!r:>10} as final answer "
          f"({'via #### marker' if cheap_stated  else 'via fallback regex'})  "
          f"{'✓' if _float_eq(cheap_extracted, truth) else '✗'}")
    print(f"    Strong ({STRONG_MODEL})  stated  {strong_extracted!r:>10} as final answer "
          f"({'via #### marker' if strong_stated else 'via fallback regex'})  "
          f"{'✓' if _float_eq(strong_extracted, truth) else '✗'}")

    if not _float_eq(strong_extracted, truth):
        if strong_stated:
            # The model wrote #### <wrong_number> — genuine reasoning error
            print(
                f"\n  VERDICT: GENUINE REASONING ERROR.\n"
                f"  {STRONG_MODEL} explicitly wrote '#### {strong_extracted}' as its final\n"
                f"  answer.  The extraction is correct; the model's math is wrong.\n"
                f"  Look at the step where the intermediate value {strong_extracted} first\n"
                f"  appears in the strong-tier response above."
            )
        else:
            # Regex grabbed an intermediate number, not the stated answer
            print(
                f"\n  VERDICT: LIKELY EXTRACTION BUG.\n"
                f"  {STRONG_MODEL} did NOT end its response with '#### {strong_extracted}'.\n"
                f"  The regex fell back to the last number in the whole text, which\n"
                f"  happened to be {strong_extracted!r} — probably an intermediate step.\n"
                f"  FIX: see suggested patch below."
            )
            _suggest_fix()
    else:
        print(f"\n  VERDICT: Correct answer extracted from {STRONG_MODEL} — no bug here.")

    if _float_eq(strong_extracted, truth) and not _float_eq(cheap_extracted, truth):
        print(f"\n  NOTE: Escalation HELPED for Q{qid} — cheap was wrong, strong was right.")
    elif not _float_eq(strong_extracted, truth) and _float_eq(cheap_extracted, truth):
        print(f"\n  NOTE: Escalation HURT for Q{qid} — cheap was right, strong introduced an error.")
    elif not _float_eq(strong_extracted, truth) and not _float_eq(cheap_extracted, truth):
        print(f"\n  NOTE: Both tiers wrong for Q{qid} — inherent difficulty, not a cascade issue.")


def _suggest_fix() -> None:
    print("""
  Suggested minimal fix for _extract_number in strategies.py:
  ─────────────────────────────────────────────────────────────
  Current behaviour when '####' is absent: takes the LAST number in the
  entire response.  This is fragile when the model writes a long chain of
  intermediate steps that end with a number that is not the answer.

  Option A — require '####' marker, return '' if absent (strictest):
      if "####" not in text:
          return ""          # force a miss rather than a wrong extraction
      ...

  Option B — look for the last '####' occurrence AND fall back to the
  last number only in the final sentence (looser but more robust):
      last_sentence = text.rstrip().rsplit("\\n", 1)[-1]
      nums = re.findall(r"-?\\d+(?:,\\d{3})*(?:\\.\\d+)?", last_sentence)
      return nums[-1].replace(",", "") if nums else ""

  For a seminar demo, Option A is the safest: it surfaces the failure
  honestly rather than guessing wrong from intermediate arithmetic.
  """)


if __name__ == "__main__":
    main()
