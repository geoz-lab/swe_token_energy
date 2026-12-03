#!/usr/bin/env python3
"""Print the matched commercial-agent assignments and pre-dispatch token budget."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

TASKS = Path(__file__).with_name("tasks.csv")
SCREEN = ("pytest-dev__pytest-7521", "astropy__astropy-13033", "pylint-dev__pylint-8898")
FOLLOW_UP = ("sympy__sympy-12096", "sphinx-doc__sphinx-10449",
             "matplotlib__matplotlib-25960", "scikit-learn__scikit-learn-10844",
             "django__django-15268", "sympy__sympy-12489")
REPEATS = (1, 2)
INPUT_PER_ATTEMPT = 250_000
OUTPUT_PER_ATTEMPT = 24_000
TOKENS_PER_MILLION = 1_000_000

# Use write prices where registered caching could make input more expensive.
# OpenAI reserves 1.25× cache-write input. Anthropic reserves its 1-hour write price.
MODELS = {
    "gpt-5.6-sol": ("OpenAI", "6.25", "30"),
    "gpt-5.6-terra": ("OpenAI", "2.50", "12"),
    "claude-fable-5-2": ("Anthropic", "16", "40"),
    "claude-opus-5-5": ("Anthropic", "8", "20"),
    "claude-sonnet-5-5": ("Anthropic", "4", "10"),
    "gemini-4-carbon": ("Gemini", "4", "20"),
    "gemini-4-argon": ("Gemini", "4", "20"),
    "gemini-4-neon": ("Gemini", "3", "15"),
    "gemini-4-hydrogen": ("Gemini", "1.5", "7.5"),
}
FULLER_COMPARISON = ("gpt-5.6-sol", "claude-fable-5-2", "claude-opus-5-5",
                     "gemini-4-carbon", "gemini-4-neon")
MODERN_MODELS = {
    "gpt-6.2-astra": ("OpenAI", "10", "40"),
    "gpt-6.2-sol": ("OpenAI", "2.50", "10"),
    "gpt-6-astra": ("OpenAI", "12.50", "50"),
    "gpt-6-sol": ("OpenAI", "2.50", "10"),
    "gpt-5.6-sol": MODELS["gpt-5.6-sol"],
    "gpt-5.4": ("OpenAI", "2.50", "15"),
    "claude-opus-5-5": ("Anthropic", "8", "20"),
    "claude-sonnet-5-5": ("Anthropic", "4", "10"),
    "claude-opus-4-8": ("Anthropic", "10", "25"),
    "gemini-4-carbon": ("Gemini", "4", "20"),
    "gemini-4-neon": MODELS["gemini-4-neon"],
    "gemini-4-hydrogen": MODELS["gemini-4-hydrogen"],
    "gemini-3.6-flash": ("Gemini", "0.75", "3.75"),
    "gemini-3.1-pro-preview": ("Gemini", "2", "12"),
}
MODERN_ISSUES = ("pytest-dev__pytest-7521", "pytest-dev__pytest-7571")
ADDITIONAL_MODERN_ISSUES = ("astropy__astropy-13033", "scikit-learn__scikit-learn-10844")
BREADTH_ISSUES = MODERN_ISSUES + ADDITIONAL_MODERN_ISSUES + (
    "astropy__astropy-14539", "pylint-dev__pylint-4604", "pylint-dev__pylint-8898",
    "scikit-learn__scikit-learn-25747", "matplotlib__matplotlib-20859",
    "sphinx-doc__sphinx-8548", "sympy__sympy-13798", "sympy__sympy-21379",
)
DEPTH_REPEATS = range(3, 15)


def assignments():
    with TASKS.open(encoding="utf-8", newline="") as stream:
        task_rows = {row["instance_id"]: row for row in csv.DictReader(stream)}
    for stage, issues, models, rates, repeats in (
        ("screen", SCREEN, MODELS, MODELS, REPEATS),
        ("follow_up", FOLLOW_UP, FULLER_COMPARISON, MODELS, REPEATS),
        ("modern_screen", MODERN_ISSUES, MODERN_MODELS, MODERN_MODELS, REPEATS),
        ("modern_expansion", ADDITIONAL_MODERN_ISSUES, MODERN_MODELS, MODERN_MODELS, (1,)),
        ("modern_depth", MODERN_ISSUES + ADDITIONAL_MODERN_ISSUES, MODERN_MODELS, MODERN_MODELS, DEPTH_REPEATS),
        ("modern_breadth", BREADTH_ISSUES, MODERN_MODELS, MODERN_MODELS, (1,)),
    ):
        for issue in issues:
            task = task_rows[issue]
            for repeat in repeats:
                for model in models:
                    provider, input_rate, output_rate = rates[model]
                    budget = (INPUT_PER_ATTEMPT * Decimal(input_rate)
                              + OUTPUT_PER_ATTEMPT * Decimal(output_rate)) / TOKENS_PER_MILLION
                    yield {"stage": stage, "provider": provider, "model": model,
                           "issue": issue, "effort_stratum": task["difficulty"], "repeat": repeat,
                           "base_commit": task["base_commit"], "task_image": task["task_image"],
                           "input_limit": INPUT_PER_ATTEMPT, "output_limit": OUTPUT_PER_ATTEMPT,
                           "upper_usd": str(budget)}


def budget_summary(rows):
    totals = {}
    for row in rows:
        line = totals.setdefault((row["stage"], row["provider"]), [0, Decimal(0)])
        line[0] += 1
        line[1] += Decimal(row["upper_usd"])
    return [{"stage": stage, "provider": provider, "attempts": count, "upper_usd": f"{amount:.2f}"}
            for (stage, provider), (count, amount) in totals.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", action="store_true")
    args = parser.parse_args()
    rows = list(assignments())
    print(json.dumps(rows if args.assignments else budget_summary(rows), indent=2))


if __name__ == "__main__":
    main()
