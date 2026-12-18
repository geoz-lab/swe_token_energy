"""Cross-check native call accounting, grading, matched blocks and resource totals."""
from collections import defaultdict
import math
import numpy as np
from simulate import D, read, write


def agents():
    calls = read(D / "agents/calls.csv")
    attempts = read(D / "agents/attempts.csv")
    panel = defaultdict(list)
    for row in calls:
        panel[row["model"], row["suite"], row["task"]].append(row)
        assert 0 <= int(row["cache"] or 0) <= int(row["input"]) and int(row["generated"]) >= 0
    verified = {r["instance_id"] for r in read(D / "agents/verified_tasks.csv")}
    proposals = {r["task"] for r in read(D / "agents/lancer_register.csv")}
    models = {r["model"] for r in attempts}
    assert (len(models), len(verified), len(proposals)) == (10, 5, 104)
    assert set(panel) == {(m, s, t) for m in models for s, bank in
                          (("Verified", verified), ("Lancer", proposals)) for t in bank}
    assert len(panel) == len(attempts) == 1090
    grades = {(r["model"], r["task"]): r["status"] for r in read(D / "agents/grade_recheck.csv")}
    scores = {(r["model"], r["task"]): r for r in read(D / "agents/proposal_scoring_sensitivity.csv")}
    assert len(grades) == 31 and len(scores) == 1040
    assert sum(int(s["explicit_correct"]) for s in scores.values()) == 641
    passed = {"Verified": 0, "Lancer": 0}
    for r in attempts:
        model, suite, task = r["model"], r["suite"], r["task"]
        group = panel.pop((model, suite, task))
        assert r["matched"] == "1" and r["status"] == "complete"
        assert len(group) == int(r["calls"]) == len({x["call"] for x in group})
        for col, field in (("input","input"), ("output","generated"), ("cache","cache")):
            assert int(r[col]) == sum(int(x[field] or 0) for x in group)
        assert math.isclose(float(r["seconds"]), sum(float(x["seconds"]) for x in group))
        if suite == "Verified":
            assert grades.get((model, task), r["outcome_reason"]) == r["outcome_reason"]
            correct = int(grades.get((model, task)) == "accepted")
        else:
            correct = int(scores[model, task]["primary_correct"])
        assert int(r["accepted"]) == correct
        passed[suite] += correct
    assert passed == {"Verified": 29, "Lancer": 568}
    totals = {r["quantity"]: float(r["value"]) for r in read(D / "research_resources.csv")}
    assert totals["main_panel_responses"] == len(calls) == 1566
    for key in ("input", "generated"):
        assert totals["main_panel_" + key] == sum(int(x[key]) for x in calls)
    assert math.isclose(totals["total_observed_kwh"], sum(totals[k] for k in
                        ("baseline_kwh", "new_bridge_kwh", "new_replay_kwh")))
    facility = totals["total_observed_kwh"] * 1.2 * 1.287
    assert math.isclose(facility, totals["covered_facility_kwh"])
    assert math.isclose(facility * 429.983 * 0.45359237 / 1000, totals["covered_kg_co2e"])
    print(len(calls), "calls,", len(attempts), "attempts, strict outcomes", passed)


def metering():
    keys = ("model", "stack", "family", "revision")
    groups, records = defaultdict(list), defaultdict(list)
    for r in read(D / "gpu/requests.csv"):
        records[tuple(r[k] for k in keys) + (r["block"],)].append(r)
    summaries = []
    for b in read(D / "gpu/blocks.csv"):
        config = tuple(b[k] for k in keys)
        block = records.pop(config + (b["block"],))
        assert len(block) == int(b["n"]) == 32
        assert {int(r["index"]) for r in block} == set(range(32))
        assert all((int(r["input_tokens"]), int(r["output_tokens"])) == (8192, 1024) for r in block)
        assert math.isclose(float(b["gpu_j"]) / float(b["seconds"]), float(b["mean_w"]))
        assert math.isclose(float(b["gpu_j"]) / (32 * 1024), float(b["j_per_generated"]))
        first = [float(r["ttft_s"]) for r in block]
        assert math.isclose(float(b["ttft_p50_s"]), np.median(first))
        post = 1000 * (float(b["seconds"]) - sum(first)) / (32 * 1023)
        assert math.isclose(float(b["postfirst_ms"]), post)
        if b["postfirst_direct_ms"]:
            request_time = sum(float(r["request_s"]) for r in block)
            direct = 1000 * (request_time - sum(first)) / (32 * 1023)
            assert math.isclose(float(b["postfirst_direct_ms"]), direct)
        groups[config].append((b, block))
    assert not records and len(groups) == 22 and sum(map(len, groups.values())) == 50
    for config, pairs in groups.items():
        ttft = [float(r["ttft_s"]) for _, block in pairs for r in block]
        row = dict(zip(keys, config))
        row.update(requests=len(ttft), blocks=len(pairs), power_limit_w=pairs[0][0]["power_limit_w"])
        for p in (10, 50, 90):
            row[f"ttft_p{p}_s"] = np.percentile(ttft, p)
        for key in ("j_per_generated", "postfirst_ms"):
            values = [float(b[key]) for b, _ in pairs]
            for label, measure in (("min", min), ("median", np.median), ("max", max)):
                row[key + "_" + label] = measure(values)
        summaries.append(row)
    write(D / "gpu/configuration_summary.csv", summaries)
    print(len(groups), "configurations, 50 blocks, 1600 serial requests")


if __name__ == "__main__":
    agents()
    metering()
