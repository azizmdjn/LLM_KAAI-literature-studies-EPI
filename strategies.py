"""
strategies.py — Seven inference strategies over a single math question:
standard, CoT, self-consistency, cascade_light, cascade_strong, constrained,
verified.

Each public function has signature:
    fn(question: str) -> tuple[str, int, bool | None]
        str       — extracted numeric answer
        int       — total tokens consumed across ALL API calls for that question
        bool|None — whether escalation to the strong tier occurred
                    (None for strategies that never escalate)

LangSmith tracing is used when the `langsmith` package is installed AND
LANGSMITH_TRACING=true is set in the environment.  If either condition
is absent the code runs identically without any tracing overhead.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Optional, Tuple

from openai import OpenAI

# ---------------------------------------------------------------------------
# Graceful LangSmith import
# ---------------------------------------------------------------------------
try:
    from langsmith import traceable as _traceable  # type: ignore

    def traceable(*args, **kwargs):
        """Thin passthrough so @traceable and @traceable(name=…) both work."""
        return _traceable(*args, **kwargs)

except ImportError:
    def traceable(*args, **kwargs):  # type: ignore[misc]
        """No-op fallback when langsmith is not installed."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


# ---------------------------------------------------------------------------
# OpenAI client + model constants
# ---------------------------------------------------------------------------
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


CHEAP_MODEL  = "gpt-4o-mini"
STRONG_MODEL = "gpt-4o"

# ---------------------------------------------------------------------------
# Pinned model snapshots — used only by the "constrained" strategy below.
# The five strategies above use the bare "gpt-4o-mini" / "gpt-4o" aliases
# (CHEAP_MODEL / STRONG_MODEL); at the time those strategies' results were
# recorded, those aliases resolved to these exact same dated snapshots.
# The constrained strategy pins them explicitly instead of relying on the
# alias — also because OpenAI's structured-output "strict" json_schema mode
# requires these snapshots (or later) specifically. Only the cheap snapshot
# is actually called (constrained mirrors standard's cheap-tier scope);
# the strong snapshot is defined alongside it for parity/future use.
CONSTRAINED_CHEAP_MODEL  = "gpt-4o-mini-2024-07-18"
CONSTRAINED_STRONG_MODEL = "gpt-4o-2024-08-06"

# Logprob-gated cascade: accept cheap answer when exp(avg_logprob) >= threshold
LOGPROB_THRESHOLD = 0.95

# System prompts
_SYS_DIRECT = (
    "You are a concise math solver. "
    "Solve the problem and output ONLY the final numeric answer — "
    "no words, no units, just the number."
)
_SYS_COT = (
    "You are a careful math solver. "
    "Think step-by-step, then write your final answer on the last line "
    "in the format:  #### <number>"
)

# ---------------------------------------------------------------------------
# Per-run log for cascade_strong — cleared by main.py before each run
# ---------------------------------------------------------------------------
# Each entry: {"confidence": float, "escalated": bool}
cascade_strong_log: list[dict] = []


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _raw_call(
    model: str,
    messages: list,
    temperature: float = 0.0,
    n: int = 1,
    max_tokens: int = 1024,
    response_format: dict | None = None,
) -> Tuple[list[str], int]:
    """OpenAI chat call → (list_of_response_texts, total_tokens).

    ``response_format`` is optional and only passed through when set, so
    existing callers (which never set it) get byte-identical behavior.
    """
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        n=n,
        max_tokens=max_tokens,
    )
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = _get_client().chat.completions.create(**kwargs)
    texts = [c.message.content or "" for c in response.choices]
    tokens = response.usage.prompt_tokens + response.usage.completion_tokens
    return texts, tokens


def _raw_call_logprobs(
    model: str,
    messages: list,
    max_tokens: int = 1024,
) -> Tuple[str, int, float]:
    """Single OpenAI call with logprobs=True → (text, total_tokens, confidence).

    confidence = exp(mean(token_logprob)) over all completion tokens.
    """
    response = _get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        n=1,
        max_tokens=max_tokens,
        logprobs=True,
    )
    choice = response.choices[0]
    text = choice.message.content or ""
    tokens = response.usage.prompt_tokens + response.usage.completion_tokens

    lp_content = choice.logprobs.content if (choice.logprobs and choice.logprobs.content) else []
    if lp_content:
        avg_lp = sum(t.logprob for t in lp_content) / len(lp_content)
        confidence = math.exp(avg_lp)
    else:
        confidence = 0.0

    return text, tokens, confidence


def _extract_number(text: str) -> str:
    """Pull the last numeric value from a model response.

    Handles:
    - '#### 42' (GSM8K-style)
    - 'The answer is 1,234.'
    - Plain '42'
    - Negative numbers
    """
    if "####" in text:
        candidate = text.split("####")[-1].strip()
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", candidate)
        if nums:
            return nums[0].replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else ""


# ---------------------------------------------------------------------------
# Strategy 1 — Standard prompting (direct answer, cheap model)
# ---------------------------------------------------------------------------

@traceable(name="standard_prompting", run_type="chain")
def standard(question: str) -> Tuple[str, int, None]:
    """One-shot direct answer with gpt-4o-mini."""
    messages = [
        {"role": "system", "content": _SYS_DIRECT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(CHEAP_MODEL, messages, temperature=0.0)
    return _extract_number(texts[0]), tokens, None


# ---------------------------------------------------------------------------
# Strategy 2 — Chain-of-Thought (cheap model)
# ---------------------------------------------------------------------------

@traceable(name="chain_of_thought", run_type="chain")
def chain_of_thought(question: str) -> Tuple[str, int, None]:
    """CoT prompt with gpt-4o-mini."""
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(CHEAP_MODEL, messages, temperature=0.0)
    return _extract_number(texts[0]), tokens, None


# ---------------------------------------------------------------------------
# Strategy 3 — Self-Consistency (k=5 samples, majority vote, cheap model)
# ---------------------------------------------------------------------------

@traceable(name="self_consistency_k5", run_type="chain")
def self_consistency(question: str, k: int = 5) -> Tuple[str, int, None]:
    """k independent CoT samples → majority-vote answer with gpt-4o-mini."""
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(CHEAP_MODEL, messages, temperature=0.7, n=k)
    answers = [_extract_number(t) for t in texts]
    majority = Counter(answers).most_common(1)[0][0]
    return majority, tokens, None


# ---------------------------------------------------------------------------
# Strategy 4 — Cascade Light (cheap CoT → 3-sample confidence → escalate)
# ---------------------------------------------------------------------------

@traceable(name="cascade_light_step1_cheap_cot", run_type="chain")
def _cascade_cheap_cot(question: str) -> Tuple[str, int]:
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(CHEAP_MODEL, messages, temperature=0.0)
    return _extract_number(texts[0]), tokens


@traceable(name="cascade_light_step2_confidence_check", run_type="chain")
def _cascade_confidence_check(question: str) -> Tuple[bool, str, int]:
    """3 cheap samples → (agreed, majority_answer, tokens).

    ``agreed`` is True when at least 2 of the 3 samples give the same answer.
    """
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(CHEAP_MODEL, messages, temperature=0.7, n=3)
    answers = [_extract_number(t) for t in texts]
    most_common, count = Counter(answers).most_common(1)[0]
    return count >= 2, most_common, tokens


@traceable(name="escalate_to_strong_model", run_type="chain")
def _escalate(question: str) -> Tuple[str, int]:
    """Fresh CoT call on the strong model (shared by both cascade strategies)."""
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(STRONG_MODEL, messages, temperature=0.0)
    return _extract_number(texts[0]), tokens


@traceable(name="cascade_light", run_type="chain")
def cascade_light(question: str) -> Tuple[str, int, bool]:
    """Two-tier cascade (light): cheap CoT + 3-sample majority vote; escalate if uncertain."""
    total_tokens = 0

    _, t1 = _cascade_cheap_cot(question)
    total_tokens += t1

    agreed, conf_answer, t2 = _cascade_confidence_check(question)
    total_tokens += t2

    if agreed:
        return conf_answer, total_tokens, False

    strong_answer, t3 = _escalate(question)
    total_tokens += t3
    return strong_answer, total_tokens, True


# ---------------------------------------------------------------------------
# Strategy 5 — Cascade Strong (logprob-gated escalation)
# ---------------------------------------------------------------------------

@traceable(name="cascade_strong_step1_cheap_logprobs", run_type="chain")
def _cascade_strong_cheap_step(question: str) -> Tuple[str, int, float]:
    """Single cheap CoT call with logprobs → (answer, tokens, confidence).

    confidence = exp(mean token logprob) ∈ (0, 1].
    """
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    text, tokens, confidence = _raw_call_logprobs(CHEAP_MODEL, messages)
    return _extract_number(text), tokens, confidence


@traceable(name="cascade_strong", run_type="chain")
def cascade_strong(question: str) -> Tuple[str, int, bool]:
    """Logprob-gated cascade: one cheap CoT call; escalate if confidence < THRESHOLD.

    LOGPROB_THRESHOLD (default 0.85) controls the escalation trigger.
    Confidence = exp(mean(completion token logprobs)).
    """
    total_tokens = 0

    answer, t1, confidence = _cascade_strong_cheap_step(question)
    total_tokens += t1

    if confidence >= LOGPROB_THRESHOLD:
        cascade_strong_log.append({"confidence": confidence, "escalated": False})
        return answer, total_tokens, False

    # Low confidence — escalate to strong model
    strong_answer, t2 = _escalate(question)
    total_tokens += t2
    cascade_strong_log.append({"confidence": confidence, "escalated": True})
    return strong_answer, total_tokens, True


# ---------------------------------------------------------------------------
# Strategy 6 — Constrained (decode-time output-format constraint, cheap model)
#
# Approximates what LMQL's decode-time constraint would give you — forcing
# every token to land in `Answer: <NUMBER>` — but via the OpenAI API's own
# structured-output mechanism (response_format=json_schema, strict mode)
# rather than the LMQL library itself. Question: does constraining the
# *format* (not the reasoning) cut tokens without hurting accuracy, relative
# to the closest existing baseline (`standard`, also cheap-tier, also
# no-reasoning)?
# ---------------------------------------------------------------------------

_SYS_CONSTRAINED = (
    "You are a concise math solver operating under a strict output constraint. "
    "Respond with ONLY the final numeric answer to the problem — "
    "no reasoning, no restatement of the question, no units, no filler text."
)

# Structured-output schema: forces the response into {"answer": <number>},
# the JSON-mode equivalent of a decode-time `Answer: <NUMBER>` constraint.
_CONSTRAINED_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "math_answer",
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "number"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

# Fallback parser for the literal "Answer: <NUMBER>" format, used only if a
# response ever arrives outside the JSON schema (e.g. schema unsupported).
_ANSWER_LINE_RE = re.compile(r"^\s*Answer:\s*(-?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)

# Per-run log for constrained — cleared by main.py before each run.
# Each entry: {"retries": int}
constrained_log: list[dict] = []


def _extract_constrained_answer(text: str) -> Optional[str]:
    """Parse a constrained response: JSON schema output first
    (``{"answer": <number>}``), falling back to a literal 'Answer: <NUMBER>'
    line. Returns None if neither format is satisfied (a format violation)."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "answer" in obj:
            return str(obj["answer"])
    except (json.JSONDecodeError, TypeError):
        pass

    match = _ANSWER_LINE_RE.match(text.strip())
    if match:
        return match.group(1)

    return None


@traceable(name="constrained_structured_call", run_type="chain")
def _constrained_call(question: str) -> Tuple[str, int, int]:
    """One structured-output call; retries once (with a corrective nudge) if
    the response violates the required format. Returns
    (answer, total_tokens, retry_count)."""
    messages = [
        {"role": "system", "content": _SYS_CONSTRAINED},
        {"role": "user", "content": question},
    ]
    texts, tokens = _raw_call(
        CONSTRAINED_CHEAP_MODEL,
        messages,
        temperature=0.0,
        response_format=_CONSTRAINED_RESPONSE_FORMAT,
    )
    answer = _extract_constrained_answer(texts[0])
    if answer is not None:
        return answer, tokens, 0

    # Format violated — retry once with a corrective instruction appended.
    messages.append({"role": "assistant", "content": texts[0]})
    messages.append(
        {
            "role": "user",
            "content": (
                "Your previous response did not match the required format. "
                "Respond again with ONLY the numeric answer populated."
            ),
        }
    )
    retry_texts, retry_tokens = _raw_call(
        CONSTRAINED_CHEAP_MODEL,
        messages,
        temperature=0.0,
        response_format=_CONSTRAINED_RESPONSE_FORMAT,
    )
    tokens += retry_tokens
    answer = _extract_constrained_answer(retry_texts[0]) or ""
    return answer, tokens, 1


# ---------------------------------------------------------------------------
# Strategy 7 — Verified (execution-verified escalation trigger, cheap model
# + conditional strong-tier escalation)
#
# EcoAssistant-style trigger: instead of escalating on low logprob confidence
# (cascade_strong), the cheap tier emits its reasoning plus a one-line
# arithmetic expression representing its own calculation. That expression is
# executed and compared against the model's own stated answer. Escalation
# happens ONLY on internal inconsistency (expression result != stated
# answer) — never on confidence, and never based on whether the answer is
# actually correct.
# ---------------------------------------------------------------------------

_SYS_VERIFIED = (
    "You are a careful math solver. Think step-by-step. "
    "Then, on the second-to-last line, output your calculation as a single-line "
    "Python arithmetic expression using only numbers, + - * / ( ) and . "
    "(no variables, no function calls) that computes the final answer, in the "
    "exact form:\n"
    "Expression: <expression>\n"
    "On the last line, output the final numeric answer in the exact form:\n"
    "Answer: <number>"
)

# Only digits, whitespace, arithmetic operators, and underscore (Python's
# digit-separator syntax, e.g. 80_000) are permitted — checked BEFORE eval()
# ever sees the string. Sandbox choice: a regex whitelist + eval() with an
# empty __builtins__ namespace, rather than a subprocess. Reasoning: no
# letters are permitted at all, so no name can be spelled that would
# resolve to anything callable (no `__import__`, no `os.system` — nothing
# alphabetic is even representable). Underscore alone doesn't change that:
# a bare `_` only parses as an identifier reference, and with globals/locals
# both empty, referencing it raises a NameError (caught, treated as a
# failed evaluation) rather than resolving to anything. A subprocess would
# add process-spawn latency and IPC complexity for a task (one-line
# arithmetic on a fixed character set) too narrow to need OS-level isolation.
_SAFE_EXPR_RE = re.compile(r"^[0-9_+\-*/().\s]+$")

_EXPRESSION_LINE_RE = re.compile(r"Expression:\s*(.+)")
_ANSWER_VALUE_RE = re.compile(r"Answer:\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")

# Per-run log for verified — cleared by main.py before each run.
# Each entry: {"escalated": bool, "matched": bool, "expression": str|None,
#              "expression_result": float|None, "cheap_answer": str,
#              "final_answer": str, "input_tokens": int, "output_tokens": int}
verified_log: list[dict] = []


def _raw_call_split(
    model: str,
    messages: list,
    temperature: float = 0.0,
    n: int = 1,
    max_tokens: int = 1024,
) -> Tuple[list[str], int, int]:
    """Same OpenAI chat call as _raw_call, but returns (texts, input_tokens,
    output_tokens) separately instead of pre-summed. Added for 'verified'
    (and any future strategy) that needs per-call input/output granularity;
    _raw_call itself is untouched and still used by every existing strategy."""
    response = _get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        n=n,
        max_tokens=max_tokens,
    )
    texts = [c.message.content or "" for c in response.choices]
    return texts, response.usage.prompt_tokens, response.usage.completion_tokens


def _safe_eval_expression(expr: str) -> Optional[float]:
    """Evaluate a whitelisted arithmetic-only expression. Returns None if the
    expression contains anything outside the whitelist, fails to parse, or
    doesn't evaluate to a number."""
    if not expr or not _SAFE_EXPR_RE.match(expr):
        return None
    try:
        result = eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        return None
    return float(result)


def _parse_float(s: str) -> Optional[float]:
    try:
        return float(s.strip().replace(",", ""))
    except (ValueError, AttributeError):
        return None


@traceable(name="verified_step1_cheap_cot_plus_expression", run_type="chain")
def _verified_cheap_step(question: str) -> Tuple[str, int, int, Optional[str], Optional[float], bool]:
    """One cheap CoT call that also emits a checkable arithmetic expression.
    Returns (stated_answer, input_tokens, output_tokens, expression,
    expression_result, matched)."""
    messages = [
        {"role": "system", "content": _SYS_VERIFIED},
        {"role": "user", "content": question},
    ]
    texts, in_tok, out_tok = _raw_call_split(CHEAP_MODEL, messages, temperature=0.0)
    text = texts[0]

    expr_match = _EXPRESSION_LINE_RE.search(text)
    expression = expr_match.group(1).strip() if expr_match else None

    ans_match = _ANSWER_VALUE_RE.search(text)
    stated_answer = ans_match.group(1).replace(",", "") if ans_match else _extract_number(text)

    expr_result = _safe_eval_expression(expression) if expression else None
    stated_value = _parse_float(stated_answer)
    matched = (
        expr_result is not None
        and stated_value is not None
        and abs(expr_result - stated_value) < 1e-6
    )

    return stated_answer, in_tok, out_tok, expression, expr_result, matched


@traceable(name="verified_escalate_split", run_type="chain")
def _escalate_split(question: str) -> Tuple[str, int, int]:
    """Fresh CoT call on the strong model, with input/output tokens reported
    separately. Mirrors _escalate() above (functionally identical prompt),
    but _escalate() itself is left untouched since cascade_light and
    cascade_strong both still depend on its (text, combined_tokens) return."""
    messages = [
        {"role": "system", "content": _SYS_COT},
        {"role": "user", "content": question},
    ]
    texts, in_tok, out_tok = _raw_call_split(STRONG_MODEL, messages, temperature=0.0)
    return _extract_number(texts[0]), in_tok, out_tok


@traceable(name="verified", run_type="chain")
def verified(question: str) -> Tuple[str, int, bool]:
    """Execution-verified escalation trigger: cheap CoT + self-reported
    arithmetic expression; escalate to the strong tier only if executing the
    expression disagrees with the model's own stated answer (never on
    confidence, and never on whether the answer is actually correct)."""
    cheap_answer, in1, out1, expression, expr_result, matched = _verified_cheap_step(question)

    if matched:
        verified_log.append(
            {
                "escalated": False,
                "matched": True,
                "expression": expression,
                "expression_result": expr_result,
                "cheap_answer": cheap_answer,
                "final_answer": cheap_answer,
                "input_tokens": in1,
                "output_tokens": out1,
            }
        )
        return cheap_answer, in1 + out1, False

    strong_answer, in2, out2 = _escalate_split(question)
    verified_log.append(
        {
            "escalated": True,
            "matched": False,
            "expression": expression,
            "expression_result": expr_result,
            "cheap_answer": cheap_answer,
            "final_answer": strong_answer,
            "input_tokens": in1 + in2,
            "output_tokens": out1 + out2,
        }
    )
    return strong_answer, in1 + out1 + in2 + out2, True


@traceable(name="constrained", run_type="chain")
def constrained(question: str) -> Tuple[str, int, None]:
    """One-shot direct answer with gpt-4o-mini-2024-07-18, decode-time
    constrained to {"answer": <number>} via OpenAI structured outputs
    (json_schema strict mode)."""
    answer, tokens, retries = _constrained_call(question)
    constrained_log.append({"retries": retries})
    return answer, tokens, None
