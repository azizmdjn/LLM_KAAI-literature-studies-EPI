"""
main.py — End-to-end runner for the EPI token-economics demo.

Usage:
    python main.py          # runs with 20 questions (default)
    python main.py 5        # quick smoke-test with 5 questions
    python main.py 25       # full run (hard cap)
"""

from __future__ import annotations

import os
import sys

import pandas as pd
from dotenv import load_dotenv

# Load .env before importing anything that reads env vars
load_dotenv()

from data import load_sample
from epi import C_VALUES, compute_epi, generate_outputs
import strategies

# ---------------------------------------------------------------------------
# Strategy registry — order determines print/CSV order
# ---------------------------------------------------------------------------
STRATEGIES = {
    "standard":         strategies.standard,
    "cot":              strategies.chain_of_thought,
    "self_consistency": strategies.self_consistency,
    "cascade_light":    strategies.cascade_light,
    "cascade_strong":   strategies.cascade_strong,
    "constrained":      strategies.constrained,
    "verified":         strategies.verified,
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# Strategies that track escalation (will have a non-None "escalated" column)
ESCALATING_STRATEGIES = {"cascade_light", "cascade_strong", "verified"}

# Strategies that track format-retry count (will have a non-NA "retries" column)
RETRY_TRACKING_STRATEGIES = {"constrained"}

# Strategies that log input/output tokens separately (non-NA "matched",
# "input_tokens", "output_tokens" columns)
VERIFIED_LOG_STRATEGIES = {"verified"}


# ---------------------------------------------------------------------------
# Answer comparison
# ---------------------------------------------------------------------------

def is_correct(predicted: str, ground_truth: str) -> bool:
    """Numeric-aware equality (tolerates trailing .0, commas, whitespace)."""
    predicted    = predicted.strip().replace(",", "")
    ground_truth = ground_truth.strip().replace(",", "")
    try:
        return abs(float(predicted) - float(ground_truth)) < 0.5
    except ValueError:
        return predicted == ground_truth


# ---------------------------------------------------------------------------
# cascade_strong escalation summary
# ---------------------------------------------------------------------------

def _print_cascade_strong_summary() -> None:
    log = strategies.cascade_strong_log
    if not log:
        return
    accepted  = [e for e in log if not e["escalated"]]
    escalated = [e for e in log if e["escalated"]]
    n = len(log)
    avg_conf_acc = (sum(e["confidence"] for e in accepted)  / len(accepted)  if accepted  else float("nan"))
    avg_conf_esc = (sum(e["confidence"] for e in escalated) / len(escalated) if escalated else float("nan"))
    print(
        f"\n  cascade_strong threshold = {strategies.LOGPROB_THRESHOLD}\n"
        f"  Accepted at cheap tier : {len(accepted):>3}/{n}  "
        f"(avg confidence = {avg_conf_acc:.4f})\n"
        f"  Escalated to strong    : {len(escalated):>3}/{n}  "
        f"(avg confidence = {avg_conf_esc:.4f})"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_questions: int = 20) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    questions = load_sample(n_questions)
    n = len(questions)
    print(f"\nRunning EPI demo on {n} questions across {len(STRATEGIES)} strategies.\n")

    raw_rows: list[dict] = []
    strategy_metrics: dict[str, dict] = {}

    for strategy_name, strategy_fn in STRATEGIES.items():
        print(f"{'─' * 62}")
        print(f"Strategy: {strategy_name.upper()}")
        print(f"{'─' * 62}")

        # Reset the cascade_strong per-run log before each strategy
        if strategy_name == "cascade_strong":
            strategies.cascade_strong_log.clear()
        if strategy_name == "constrained":
            strategies.constrained_log.clear()
        if strategy_name == "verified":
            strategies.verified_log.clear()

        correct_count = 0
        token_totals: list[int] = []

        for i, q in enumerate(questions, start=1):
            print(
                f"  [{i:>2}/{n}] Q{q['id']:>3}: {q['question'][:60].strip()}…",
                flush=True,
            )
            try:
                predicted, tokens, escalated = strategy_fn(q["question"])
            except Exception as exc:
                print(f"         !! API error: {exc} — skipping question.")
                predicted, tokens, escalated = "", 0, None

            ok = is_correct(predicted, q["answer"])
            correct_count += ok
            token_totals.append(tokens)

            esc_marker = ""
            if escalated is True:
                esc_marker = " [↑ escalated]"
            elif escalated is False:
                esc_marker = " [cheap ✔]"

            retries = pd.NA
            retry_marker = ""
            if strategy_name in RETRY_TRACKING_STRATEGIES:
                retries = strategies.constrained_log[-1]["retries"]
                if retries:
                    retry_marker = f" [retry x{retries}]"

            matched, input_tokens, output_tokens = pd.NA, pd.NA, pd.NA
            expression, cheap_answer = pd.NA, pd.NA
            match_marker = ""
            if strategy_name in VERIFIED_LOG_STRATEGIES:
                entry = strategies.verified_log[-1]
                matched = entry["matched"]
                input_tokens = entry["input_tokens"]
                output_tokens = entry["output_tokens"]
                expression = entry["expression"]
                cheap_answer = entry["cheap_answer"]
                match_marker = " [consistent]" if matched else " [inconsistent]"

            status = "✓" if ok else "✗"
            print(
                f"         {status}  predicted={predicted!r:>8}  "
                f"truth={q['answer']!r:>8}  tokens={tokens}{esc_marker}{retry_marker}{match_marker}",
                flush=True,
            )

            row: dict = {
                "question_id":   q["id"],
                "strategy":      strategy_name,
                "correct":       ok,
                "total_tokens":  tokens,
                "predicted":     predicted,
                "ground_truth":  q["answer"],
                "escalated":     escalated if strategy_name in ESCALATING_STRATEGIES else pd.NA,
                "retries":       retries,
                "matched":       matched,
                "input_tokens":  input_tokens,
                "output_tokens": output_tokens,
                "expression":    expression,
                "cheap_answer":  cheap_answer,
            }
            raw_rows.append(row)

        accuracy  = correct_count / n
        avg_tokens = sum(token_totals) / len(token_totals) if token_totals else 0
        strategy_metrics[strategy_name] = {
            "accuracy":   accuracy,
            "avg_tokens": avg_tokens,
        }
        print(f"\n  → accuracy={accuracy:.1%}   avg_tokens={avg_tokens:.0f}")

        if strategy_name == "cascade_strong":
            _print_cascade_strong_summary()

        print()

    # ── Save raw results ──────────────────────────────────────────────────
    raw_df = pd.DataFrame(raw_rows)
    raw_path = os.path.join(OUTPUT_DIR, "raw_results.csv")
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved: {raw_path}")

    # ── EPI table + plots ─────────────────────────────────────────────────
    csv_path, full_png, focus_png, comparison_csv, comparison_png = generate_outputs(
        strategy_metrics, OUTPUT_DIR
    )
    print(f"Saved: {csv_path}")
    print(f"Saved: {full_png}")
    print(f"Saved: {focus_png}")
    if comparison_csv:
        print(f"Saved: {comparison_csv}")
    if comparison_png:
        print(f"Saved: {comparison_png}")

    # ── Console summary table ─────────────────────────────────────────────
    col_w = 18
    c_headers = "".join(f"  EPI(C={c})" for c in C_VALUES)
    print(
        f"\n{'═' * 88}\n"
        f"{'STRATEGY':<{col_w}} {'ACCURACY':>9} {'AVG TOK':>9}{c_headers}\n"
        f"{'─' * 88}"
    )
    for strat, m in strategy_metrics.items():
        A, T = m["accuracy"], m["avg_tokens"]
        epi_vals = "".join(f"  {compute_epi(A, c, T):>10.4f}" for c in C_VALUES)
        print(f"{strat:<{col_w}} {A:>9.1%} {T:>9.0f}{epi_vals}")
    print("═" * 88)
    print(
        "\nInterpretation: at C=0 EPI = accuracy (no cost concern); "
        "as C grows, high-token strategies are penalised more steeply."
    )

    # ── Cascade comparison (one-liner for the talk) ───────────────────────
    if "cascade_light" in strategy_metrics and "cascade_strong" in strategy_metrics:
        t_light  = strategy_metrics["cascade_light"]["avg_tokens"]
        t_strong = strategy_metrics["cascade_strong"]["avg_tokens"]
        a_light  = strategy_metrics["cascade_light"]["accuracy"]
        a_strong = strategy_metrics["cascade_strong"]["accuracy"]
        if t_light > 0:
            delta_pct = (t_strong - t_light) / t_light * 100
            direction = "reduction" if delta_pct < 0 else "increase"
            print(
                f"\n── Cascade comparison ──────────────────────────────────────────\n"
                f"   cascade_light  : {t_light:.0f} avg tokens, accuracy {a_light:.1%}\n"
                f"   cascade_strong : {t_strong:.0f} avg tokens, accuracy {a_strong:.1%}\n"
                f"   Token {direction}: {abs(delta_pct):.1f}%  "
                f"(logprob gate vs majority-vote gate)\n"
                f"────────────────────────────────────────────────────────────────"
            )

    # ── Standard vs Constrained comparison (Step 3 primary result) ────────
    if "standard" in strategy_metrics and "constrained" in strategy_metrics:
        a_std, t_std = strategy_metrics["standard"]["accuracy"], strategy_metrics["standard"]["avg_tokens"]
        a_con, t_con = strategy_metrics["constrained"]["accuracy"], strategy_metrics["constrained"]["avg_tokens"]
        if t_std > 0:
            token_delta_pct = (t_con - t_std) / t_std * 100
            direction = "reduction" if token_delta_pct < 0 else "increase"
            print(
                f"\n── Standard vs Constrained ───────────────────────────────────────\n"
                f"   standard    : {t_std:.0f} avg tokens, accuracy {a_std:.1%}\n"
                f"   constrained : {t_con:.0f} avg tokens, accuracy {a_con:.1%}\n"
                f"   Token {direction}: {abs(token_delta_pct):.1f}%  "
                f"(json_schema decode constraint vs direct-answer baseline)\n"
                f"────────────────────────────────────────────────────────────────────"
            )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if n > 25:
        print("Capping at 25 questions per spec.")
        n = 25
    main(n)
