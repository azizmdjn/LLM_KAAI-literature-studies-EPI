"""
data.py — Load a small math-word-problem sample.

Priority:
  1. HuggingFace `datasets` library (gsm8k, test split)
  2. Hardcoded fallback of 20 GSM8K-style questions
"""

from __future__ import annotations
import os
from typing import List, Dict

# ---------------------------------------------------------------------------
# Hardcoded fallback — 20 GSM8K-style problems with integer answers
# ---------------------------------------------------------------------------
FALLBACK_QUESTIONS: List[Dict] = [
    {
        "id": 0,
        "question": (
            "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning "
            "and bakes muffins for her friends every day with 4 eggs. She sells the "
            "remainder at the farmers' market daily for $2 per fresh duck egg. "
            "How much in dollars does she make every day at the farmers' market?"
        ),
        "answer": "18",
    },
    {
        "id": 1,
        "question": (
            "A robe takes 2 bolts of blue fiber and half that much white fiber. "
            "How many bolts in total does it take?"
        ),
        "answer": "3",
    },
    {
        "id": 2,
        "question": (
            "Josh decides to try flipping a house. He buys a house for $80,000 and then "
            "puts in $50,000 in repairs. This increased the value of the house by 150%. "
            "How much profit did he make?"
        ),
        "answer": "70000",
    },
    {
        "id": 3,
        "question": (
            "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. "
            "How many total meters does he run a week?"
        ),
        "answer": "540",
    },
    {
        "id": 4,
        "question": (
            "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, "
            "containing seeds, mealworms and vegetables to help keep them healthy. She "
            "gives the chickens their feed in three separate meals. In the morning she "
            "gives her flock of chickens 15 cups of feed. In the afternoon she gives her "
            "chickens another 25 cups of feed. How many cups of feed does she need to give "
            "her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?"
        ),
        "answer": "20",
    },
    {
        "id": 5,
        "question": (
            "Kylar went to the store to buy glasses for his new apartment. One glass costs "
            "$5, but every second glass costs only 60% of the price. Kylar wants to buy 16 "
            "glasses. How much does he need to pay for them?"
        ),
        "answer": "64",
    },
    {
        "id": 6,
        "question": (
            "Brennan was researching his family tree. He found that his great-grandparents "
            "had 4 children, each of their children had 4 children of their own, and those "
            "children also had 4 children each. How many people are in the family tree "
            "across those three generations?"
        ),
        "answer": "84",
    },
    {
        "id": 7,
        "question": (
            "A library has 9 rectangular tables and the remaining tables will be square "
            "tables. A rectangular table seats 10 people and a square table seats 4 people. "
            "The library wants to have a seating capacity of 200 people. "
            "How many square tables does the library need?"
        ),
        "answer": "26",
    },
    {
        "id": 8,
        "question": (
            "Tom is cutting a piece of wood to make a shelf. He cut the wood to 143 cm, "
            "but it is too long to fit in the bookshelf he is making. He decides to cut "
            "11 cm off the board. But it is still too long, so he cuts another 7 cm off "
            "the board. How long is the board now?"
        ),
        "answer": "125",
    },
    {
        "id": 9,
        "question": (
            "Tina makes $18.00 an hour. If she works more than 8 hours per shift, she is "
            "eligible for overtime, which is paid at 1.5× her hourly rate. If she works "
            "10 hours every day for 5 days, how much money does she make?"
        ),
        "answer": "990",
    },
    {
        "id": 10,
        "question": (
            "A school is adding 5 rows of seats to the auditorium. Each row has 8 seats "
            "and each seat costs $30. A parent donated $1,000 towards the project. "
            "How much money does the school still need?"
        ),
        "answer": "200",
    },
    {
        "id": 11,
        "question": (
            "Mark has a garden with 3 rows of 4 tomato plants, 2 rows of 5 pepper plants, "
            "and 1 row of 8 eggplant plants. He is going to harvest the vegetables. "
            "Each tomato plant produces 8 tomatoes, each pepper plant produces 3 peppers, "
            "and each eggplant plant produces 4 eggplants. "
            "How many vegetables is Mark going to harvest total?"
        ),
        "answer": "142",
    },
    {
        "id": 12,
        "question": (
            "Anna goes trick-or-treating in a suburban neighborhood with a high-density "
            "of houses. She gets 14 pieces of candy per house. If she visits 60 houses, "
            "she receives 840 pieces of candy. She trades 100 pieces with her friends "
            "and then donates 60 pieces to her school. How many pieces does she have?"
        ),
        "answer": "680",
    },
    {
        "id": 13,
        "question": (
            "John writes 20 pages a day. How long will it take him to write 3 books "
            "that are 400 pages each?"
        ),
        "answer": "60",
    },
    {
        "id": 14,
        "question": (
            "Mary does her grocery shopping on Saturday. She does her shopping only at a "
            "specific store where she is allowed a credit of $100, which must be paid in "
            "full before her next shopping trip. That week she spent the full credit limit "
            "and paid $15 of it before her next shopping trip. How much credit does Mary "
            "still need to pay before her next shopping trip?"
        ),
        "answer": "85",
    },
    {
        "id": 15,
        "question": (
            "Shawna has 7 acorns. Sheila has 5 times as many acorns as Shawna, but 3 fewer "
            "than Danny. How many acorns do they have altogether?"
        ),
        "answer": "80",
    },
    {
        "id": 16,
        "question": (
            "Three friends are buying a gift for a friend. They each pay an equal share "
            "of the total cost. If the gift costs $87 and they each have $30, how much "
            "money will each person have left after paying?"
        ),
        "answer": "1",
    },
    {
        "id": 17,
        "question": (
            "A carpenter charges $40 per hour. He worked for 6 hours on Monday, "
            "4 hours on Wednesday, and 8 hours on Saturday. How much money did he earn "
            "in total that week?"
        ),
        "answer": "720",
    },
    {
        "id": 18,
        "question": (
            "A box of grapes has 36 grapes in it. Marcus eats a third of the grapes "
            "in the box. He then gives 6 grapes to his friend. "
            "How many grapes does Marcus have left?"
        ),
        "answer": "6",
    },
    {
        "id": 19,
        "question": (
            "A farmer has 52 cows. Each cow produces 5 gallons of milk per day. "
            "The farmer sells milk for $3 per gallon. How much money does the farmer "
            "earn from milk sales in a week?"
        ),
        "answer": "5460",
    },
]


def load_sample(n: int = 20) -> List[Dict]:
    """Return up to *n* math problems as a list of dicts with keys
    ``id``, ``question``, ``answer`` (string integer).

    Tries to download gsm8k from HuggingFace first; falls back to the
    hardcoded list above.
    """
    n = min(n, 25)  # hard cap per spec

    try:
        from datasets import load_dataset  # type: ignore

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        print("Attempting to load gsm8k from HuggingFace …", flush=True)
        ds = load_dataset("openai/gsm8k", "main", split="test", token=token)
        sample: List[Dict] = []
        for i, item in enumerate(ds):
            if i >= n:
                break
            # GSM8K answers end with "#### <number>"
            raw_answer = item["answer"].split("####")[-1].strip().replace(",", "")
            sample.append(
                {
                    "id": i,
                    "question": item["question"],
                    "answer": raw_answer,
                }
            )
        print(f"Loaded {len(sample)} questions from gsm8k (HuggingFace).", flush=True)
        return sample

    except Exception as exc:
        print(
            f"Could not load gsm8k from HuggingFace ({exc}). "
            "Using hardcoded fallback questions.",
            flush=True,
        )
        return [dict(q) for q in FALLBACK_QUESTIONS[:n]]
