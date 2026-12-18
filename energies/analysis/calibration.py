"""Nonnegative energy regressions with repository-grouped cross-validation."""
from pathlib import Path
from statistics import mean
import csv
import json
import numpy as np
from scipy.optimize import nnls

ARCHIVE_J_PER_TOKEN = 326.0 / 1642.393366136234  # Archived mean board W per nominal token/s.
FEATURES = {
    "scalar": ("nominal_tokens",),
    "phase_separated": ("fresh_input", "reused_input", "generated"),
    "context_aware": ("intercept", "fresh_input", "reused_input", "generated", "decode_context_8192"),
}


def feature_row(row):
    p, c, d = (row[field] for field in ("prompt", "cached", "output"))
    return {"nominal_tokens": p + d, "intercept": 1, "fresh_input": p - c, "reused_input": c,
            "generated": d, "decode_context_8192": d * (p + d / 2) / 8192}


def matrix(rows, names):
    return np.asarray([[features[name] for name in names] for features in map(feature_row, rows)])


def fit(rows):
    y = np.asarray([row["gpu_j"] for row in rows])
    models = {"archived_scalar": {"nominal_tokens": ARCHIVE_J_PER_TOKEN}}
    for model, features in FEATURES.items():
        x = matrix(rows, features)
        scale = np.linalg.norm(x, axis=0)
        if np.any(scale == 0) or np.linalg.matrix_rank(x / scale) != len(features):
            raise ValueError(f"Calibrated features lack support for {model}")
        coefficients, _ = nnls(x / scale, y)
        models[model] = dict(zip(features, (coefficients / scale).tolist()))
    return models


def prediction(rows, coefficients):
    weights = np.asarray(list(coefficients.values()))
    return np.sum(matrix(rows, coefficients) * weights, axis=1).tolist()


def cross_validate(replay_rows, actual_rows):
    repositories = sorted({row["repo"] for row in actual_rows})
    errors = {model: [] for model in ("archived_scalar", *FEATURES)}
    totals = {model: {} for model in errors}
    for repo in repositories:
        train = [row for row in replay_rows if row["repo"] != repo]
        test_replay = [row for row in replay_rows if row["repo"] == repo]
        test_actual = [row for row in actual_rows if row["repo"] == repo]
        for model, coefficients in fit(train).items():
            errors[model].extend(abs(estimate - row["gpu_j"])
                                 for row, estimate in zip(test_replay, prediction(test_replay, coefficients)))
            for row, estimate in zip(test_actual, prediction(test_actual, coefficients)):
                group = totals[model].setdefault(row["issue"], {"observed_j": 0.0, "predicted_j": 0.0})
                group["observed_j"] += row["gpu_j"]
                group["predicted_j"] += estimate
    result = {}
    for model, groups in totals.items():
        pairs = list(groups.values())
        observed = sum(p["observed_j"] for p in pairs)
        predicted = sum(p["predicted_j"] for p in pairs)
        result[model] = {"replay_request_mae_j": mean(errors[model]),
                         "source_attempt_mae_wh": mean(abs(p["predicted_j"] - p["observed_j"]) for p in pairs) / 3600,
                         "source_signed_bias": (predicted - observed) / observed,
                         "source_predicted_wh": predicted / 3600,
                         "source_attempts": groups}
    return {"groups": repositories, "metrics": result}


def numeric(file):
    with file.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    for r in rows:
        for k in r.keys() - {"repo", "issue"}:
            r[k]=float(r[k]) if k in ("gpu_j","gpu_policy_j") else int(r[k])
    return rows


def summarize():
    actual=numeric(DATA/"calibration_requests.csv")
    replay=numeric(DATA/"replay.csv")
    policies=numeric(DATA/"calibration_attempts.csv")
    assert (len(actual),len(replay),len(policies))==(293,1156,8)
    assert all(0<=r["cached"]<=r["prompt"] and r["gpu_j"]>0 for r in actual+replay)
    expected={(r["issue"], r["request"], r["repo"], r["prompt"], r["output"], c, b)
              for r in actual for b in range(2) for c in {0,r["cached"]}}
    observed={(r["issue"],r["request"],r["repo"],r["prompt"],r["output"],r["cached"],r["block"])
              for r in replay}
    assert expected==observed and len(expected)==len(replay)
    return dict(source_policy_wh=sum(r["gpu_policy_j"] for r in policies)/3600,
                source_request_wh=sum(r["gpu_j"] for r in actual)/3600,
                final_coefficients_j=fit(replay),
                calibration_cross_validation=cross_validate(replay,actual))


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/gpu'
def main():
    fit=summarize()
    (DATA/'h100_trace_fit.json').write_text(json.dumps(fit,indent=2,allow_nan=False)+'\n')
    metrics=fit['calibration_cross_validation']['metrics']
    with (DATA/'h100_transfer_models.csv').open('w',newline='') as stream:
        fields=['model','issue','observed_Wh','predicted_Wh','error_Wh','replay_request_mae_j','source_attempt_mae_wh','source_relative_bias']
        w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');w.writeheader()
        for model,m in metrics.items():
            for issue,r in m['source_attempts'].items():
                observed,pred=r['observed_j']/3600,r['predicted_j']/3600
                w.writerow(dict(model=model,issue=issue,observed_Wh=observed,predicted_Wh=pred,error_Wh=pred-observed,
                                replay_request_mae_j=m['replay_request_mae_j'],source_attempt_mae_wh=m['source_attempt_mae_wh'],
                                source_relative_bias=m['source_signed_bias']))
    labels={'archived_scalar':'Fixed synthetic factor','scalar':'Fitted scalar','phase_separated':'Fresh/reused/generated','context_aware':'Plus context length'}
    table=[]
    for model,label in labels.items():
        m=metrics[model]
        table.append(f"{label} & {m['replay_request_mae_j']:.1f} & {m['source_attempt_mae_wh']:.3f} & {m['source_predicted_wh']:.2f} "+r"\\")
    (ROOT/'data/manuscript_values/transfer.txt').write_text('\n'.join(table)+'\n')
if __name__=='__main__':main()
