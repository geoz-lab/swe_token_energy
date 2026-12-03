#!/usr/bin/env python3
"""Check native usage and candidate grades before plotting the matched screen."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from commercial_plan import ADDITIONAL_MODERN_ISSUES, MODERN_ISSUES, MODERN_MODELS
from function_repair import ADDITIONAL_ISSUES, DATASET_SHA256, ISSUES

LABELS = {"gpt-6.2-astra": "GPT-6.2 Astra", "gpt-6.2-sol": "GPT-6.2 Sol",
          "gpt-6-astra": "GPT-6 Astra", "gpt-6-sol": "GPT-6 Sol",
          "gpt-5.6-sol": "GPT-5.6 Sol", "gpt-5.4": "GPT-5.4",
          "claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
          "claude-opus-4-8": "Claude Opus 4.8", "gemini-4-carbon": "Gemini 4 Carbon",
          "gemini-4-neon": "Gemini 4 Neon", "gemini-4-hydrogen": "Gemini 4 Hydrogen",
          "gemini-3.6-flash": "Gemini 3.6 Flash", "gemini-3.1-pro-preview": "Gemini 3.1 Pro Preview"}

def raw_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_native_receipt(row, model, index, label):
    native = row["native_usage"]
    provider = MODERN_MODELS[model][0]
    if provider == "Gemini":
        input_tokens = native["promptTokenCount"]
        generated = native["totalTokenCount"] - input_tokens
    elif provider == "Anthropic":
        input_tokens = native["input_tokens"] + sum(native.get(key) or 0 for key in
                                                   ("cache_read_input_tokens", "cache_creation_input_tokens"))
        generated = native["output_tokens"]
    else:
        input_tokens, generated = native["input_tokens"], native["output_tokens"]
        if input_tokens + generated != native["total_tokens"]:
            raise ValueError(f"OpenAI total did not reconcile for {label}")
    version = row["returned_model"]
    if (row["request"] != index or row["requested_model"] != model or input_tokens != row["input_tokens"]
            or generated != row["generated_tokens"] or type(input_tokens) is not int or input_tokens <= 0
            or type(generated) is not int or generated < 0
            or not isinstance(version, str) or not (version == model or version.startswith(model + "-"))):
        raise ValueError(f"Native usage or model identity mismatch for {label}, request {index}")


def read_attempt(root, model, issue, benchmark, repeat=1, *, registered_stage=None):
    function_task = benchmark == "HumanEvalFix"
    name = f"humaneval-{issue.rsplit('/', 1)[-1]}" if function_task else issue
    attempt = root / f"{model}-{name}"
    work = attempt / "attempt" if function_task else attempt
    summary_path = attempt / "summary.json"
    log = root / f"{attempt.name}.log"
    if not summary_path.exists() and log.exists():
        for line in reversed(log.read_text().splitlines()):
            if line.startswith("RuntimeError: https://"):
                raise ValueError(line.removeprefix("RuntimeError: "))
    summary = raw_json(summary_path)
    if (summary["model"], summary["issue"], summary["context_characters"]) != (model, issue, 24_000):
        raise ValueError(f"Configuration mismatch for {attempt.name}")
    if not function_task and summary["repeat"] != repeat:
        raise ValueError(f"Registered repetition mismatch for {attempt.name}")
    if not function_task:
        stage = registered_stage or ("modern_expansion" if issue in ADDITIONAL_MODERN_ISSUES else "modern_screen")
        if summary["stage"] != stage:
            raise ValueError(f"Registered stage mismatch for {attempt.name}")
    if summary["harness_status"] not in {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"}:
        raise ValueError(f"Infrastructure failure for {attempt.name}")
    with (work / "native-usage.jsonl").open(encoding="utf-8") as stream:
        requests = list(map(json.loads, stream))
    versions = {row["returned_model"] for row in requests}
    if not (len(versions) == 1 and 0 < len(requests) == summary["calls"] <= 40):
        raise ValueError(f"Missing requests or changing model identity for {attempt.name}")
    for index, row in enumerate(requests, 1):
        check_native_receipt(row, model, index, attempt.name)
    for field in ("input_tokens", "generated_tokens"):
        if summary[field] != sum(row[field] for row in requests):
            raise ValueError(f"Inconsistent attempt totals for {attempt.name}")

    patch = work / "prediction.patch"
    if function_task:
        grade = summary["grading"]
        if (summary["dataset_sha256"] != DATASET_SHA256 or (grade == "no_patch") == patch.is_file()
                or not (attempt / "baseline" / "passed").is_file()
                or (grade == "accepted" and not (attempt / "grade" / "test-output.txt").is_file())):
            raise ValueError(f"Function repair grade mismatch for {attempt.name}")
    elif patch.is_file():
        checked = raw_json(work / "grade" / "summary.json")
        if (checked["candidate_sha256"] != sha256(patch.read_bytes()).hexdigest()
                or checked["issue"] != issue or checked["status"] == "incomplete_grading"):
            raise ValueError(f"Independent grade missing for {attempt.name}")
        grade = checked["status"]
    else:
        grade = "no_patch"
    return {"benchmark": benchmark, "issue": issue, "model": model,
            "returned_model": versions.pop(), "grade": grade,
            "policy_status": summary["harness_status"],
            "calls": summary["calls"], "input_tokens": summary["input_tokens"],
            "generated_tokens": summary["generated_tokens"],
            "native_usage_sha256": sha256((work / "native-usage.jsonl").read_bytes()).hexdigest()}


def suite_columns(cells):
    if not cells:
        return ["--", "--", "--", "0/0"]
    calls = median(row["calls"] for row in cells)
    context = median(row["input_tokens"] / row["calls"] for row in cells) / 1000
    total = median(row["input_tokens"] + row["generated_tokens"] for row in cells) / 1000
    accepted = sum(row["grade"] == "accepted" for row in cells)
    return [f"{calls:g}", f"{context:.2f}", f"{total:.1f}", f"{accepted}/{len(cells)}"]


def repeatability(rows):
    groups = {}
    for row in rows:
        key = (row["model"], row["benchmark"], row["issue"])
        groups.setdefault(key, []).append(row)
    matched = [pair for pair in groups.values() if len(pair) == 2]
    same_endpoint = [(first, second) for first, second in matched
                     if first["returned_model"] == second["returned_model"]]
    pairs = []
    for first, second in same_endpoint:
        if first["native_usage_sha256"] == second["native_usage_sha256"]:
            raise ValueError(f"The two repetitions reuse a trace for {first['model']} on {first['issue']}")
        first_total = first["input_tokens"] + first["generated_tokens"]
        second_total = second["input_tokens"] + second["generated_tokens"]
        pairs.append({"model": first["model"], "benchmark": first["benchmark"], "issue": first["issue"],
                      "first_total": first_total, "second_total": second_total,
                      "high_to_low_token_ratio": max(first_total, second_total) / min(first_total, second_total),
                      "first_accepted": first["grade"] == "accepted", "second_accepted": second["grade"] == "accepted"})
    return {"complete_pairs": len(matched), "same_endpoint_pairs": pairs}


def write_csv(path, rows, incomplete):
    fields = ("model", "benchmark", "issue", "cohort", "repeat", "returned_model", "policy_status", "grade", "calls",
              "input_tokens", "generated_tokens", "total_tokens", "reason")
    model_order = {model: index for index, model in enumerate(LABELS)}
    records = [{**row, "total_tokens": row["input_tokens"] + row["generated_tokens"]} for row in rows] + incomplete
    records.sort(key=lambda row: (row["benchmark"], model_order[row["model"]], row["issue"], row.get("repeat", 1)))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat-run", type=Path, help="Archive for the second repetition")
    parser.add_argument("--expansion-run", type=Path, help="Archive for the four additional issues")
    parser.add_argument("--models", nargs="+", choices=MODERN_MODELS, default=list(MODERN_MODELS))
    parser.add_argument("--table", type=Path, help="Write LaTeX rows for the validated attempts")
    parser.add_argument("--csv", type=Path, help="Write a token and outcome row for each assignment")
    args = parser.parse_args()
    run_paths = [path.resolve() for path in (args.run, args.repeat_run, args.expansion_run) if path]
    if len(run_paths) != len(set(run_paths)):
        parser.error("Each run must use a separate archive")
    rows, incomplete = [], []
    roots = (args.run, args.repeat_run) if args.repeat_run else (args.run,)
    suites = (("SWE-bench Verified", MODERN_ISSUES, ADDITIONAL_MODERN_ISSUES),
              ("HumanEvalFix", ISSUES, ADDITIONAL_ISSUES))
    for benchmark, issues, additional in suites:
        issue_runs = [(issue, roots) for issue in issues]
        if args.expansion_run:
            issue_runs.extend((issue, (args.expansion_run,)) for issue in additional)
        for model in args.models:
            for issue, case_roots in issue_runs:
                for repeat, root in enumerate(case_roots, 1):
                    replica = {"repeat": repeat} if args.repeat_run or args.expansion_run else {}
                    if args.expansion_run:
                        replica["cohort"] = "additional" if issue in additional else "original"
                    try:
                        rows.append({**read_attempt(root, model, issue, benchmark, repeat), **replica})
                    except (FileNotFoundError, KeyError, ValueError) as err:
                        incomplete.append({"benchmark": benchmark, "model": model, "issue": issue, **replica,
                                           "reason": str(err).replace(str(root) + "/", "")})
    if args.table:
        lines = []
        for model in args.models:
            columns = [LABELS[model]]
            for suite in ("SWE-bench Verified", "HumanEvalFix"):
                cells = [r for r in rows if (r["benchmark"], r["model"]) == (suite, model)]
                columns.extend(suite_columns(cells))
            lines.append(" & ".join(columns) + r" \\")
        tex = "\n".join(lines)
        args.table.write_text("\\newcommand{\\ModernTokenRows}{%\n" + tex + "\n}\n", encoding="utf-8")
    if args.csv:
        write_csv(args.csv, rows, incomplete)
    result = {"attempts": rows, "incomplete": incomplete}
    if args.repeat_run:
        result["repeatability"] = repeatability(rows)
    print(json.dumps(result, indent=2))
