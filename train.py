import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from torch import nn

from cohort import CATEGORICAL, NUMERIC, ROOT, WORKBOOK, load_cohort

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HORIZONS = np.array([183, 365, 548])
CALIBRATION_DAY = 365


def split_cohort(x, y, seed):
    strata = x["type"] + ":" + pd.Series(y["event"], index=x.index).astype(str)
    train_val, test = train_test_split(
        np.arange(len(y)), test_size=0.20, random_state=seed, stratify=strata)
    train, validation = train_test_split(
        train_val, test_size=0.25, random_state=seed, stratify=strata.iloc[train_val])
    return {"train": train, "validation": validation, "test": test}


def test_split_hash(test):
    return hashlib.sha256(np.asarray(test, dtype="<i8").tobytes()).hexdigest()


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORICAL),
    ])


def followup(y, horizon, censoring):
    event, time = y["event"], y["time"]
    return {
        "day": int(horizon),
        "deaths_by_day": int((event & (time <= horizon)).sum()),
        "censored_before_day": int((~event & (time < horizon)).sum()),
        "censored_on_day": int((~event & (time == horizon)).sum()),
        "deaths_on_day": int((event & (time == horizon)).sum()),
        "under_observation_at_day": int((time >= horizon).sum()),
        "observed_past_day": int((time > horizon).sum()),
        "censoring_survival_train": float(censoring.predict_proba([horizon])[0]),
    }


def cancer_followup(source, test):
    eligible = source.loc[source["eligible"]]
    rows = []
    for scope, frame in (("source", source), ("eligible", eligible), ("test", eligible.iloc[test])):
        for cancer_type, group in frame.groupby("type", sort=True):
            valid = group.loc[group["valid_outcome"]]
            time, event = valid["time"], valid["OS"].eq(1)
            for day in HORIZONS:
                rows.append({
                    "scope": scope, "cancer_type": cancer_type, "day": int(day),
                    "patients": len(group), "invalid_or_missing_outcome": len(group) - len(valid),
                    "redacted": int(group["redacted"].sum()),
                    "deaths_by_day": int((event & time.le(day)).sum()),
                    "censored_before_day": int((~event & time.lt(day)).sum()),
                    "deaths_on_day": int((event & time.eq(day)).sum()),
                    "censored_on_day": int((~event & time.eq(day)).sum()),
                    "at_risk_immediately_before_day": int(time.ge(day).sum()),
                    "observed_past_day": int(time.gt(day).sum()),
                })
    return pd.DataFrame(rows)


def brier_weights(y, horizon, censoring):
    counts = followup(y, horizon, censoring)
    if counts["deaths_by_day"] == 0 or counts["observed_past_day"] == 0:
        return None, "insufficient observed deaths or survivors"
    if counts["censoring_survival_train"] <= 0:
        return None, "zero training censoring survival"
    event, time = y["event"], y["time"]
    cases = event & (time <= horizon)
    controls = time > horizon
    weights = np.zeros(len(y))
    weights[cases] = 1 / censoring.predict_proba(time[cases])
    weights[controls] = 1 / counts["censoring_survival_train"]
    status = "ok"
    if (min(cases.sum(), controls.sum()) < 20
            or counts["censoring_survival_train"] < 0.05):
        status = "low follow-up support"
    return (controls, weights), status


def brier(prediction, weighted_outcome):
    controls, weights = weighted_outcome
    return float(np.mean(weights * (controls - prediction) ** 2))


class LogisticHazard(nn.Sequential):
    def __init__(self, n_features, n_intervals):
        super().__init__(nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(32, n_intervals))


def interval_targets(y, boundaries, device):
    event, time = y["event"], y["time"]
    # An event on a boundary belongs to the interval ending there.
    event_interval = np.searchsorted(boundaries, time, side="left")
    # Censoring on a boundary completes that interval.
    completed = np.searchsorted(boundaries, time, side="right")
    intervals = np.arange(len(boundaries))[None, :]
    target = event[:, None] & (intervals == event_interval[:, None])
    observed = intervals < np.where(event, event_interval + 1, completed)[:, None]
    return (torch.as_tensor(target, dtype=torch.float32, device=device),
            torch.as_tensor(observed, device=device))


@torch.inference_mode()
def predict_neural(model, x):
    model.eval()
    # sigmoid(-logit) evaluates 1 - sigmoid(logit) stably.
    return torch.sigmoid(-model(x).double()).cumprod(dim=1)[:, :len(HORIZONS)].cpu().numpy()


def select_neural(x_train, y_train, x_val, val_weights, boundaries, device, seed, log):
    x_train = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    x_val = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    targets, observed = interval_targets(y_train, boundaries, device)
    best = (np.inf, None, None)
    for lr, decay in [(0.003, 0.001), (0.001, 0.01), (0.003, 0.1)]:
        torch.manual_seed(seed)
        model = LogisticHazard(x_train.shape[1], len(boundaries)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
        candidate_best = np.inf
        stale = 0
        for epoch in range(1, 121):
            model.train()
            losses = []
            for batch in torch.randperm(len(x_train), device=device).split(256):
                logits = model(x_train[batch])
                terms = nn.functional.binary_cross_entropy_with_logits(
                    logits, targets[batch], reduction="none")
                loss = (terms * observed[batch]).sum(dim=1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach() * len(batch))
            score = brier(predict_neural(model, x_val)[:, 1], val_weights)
            settings = {"epoch": epoch, "lr": lr, "weight_decay": decay}
            log.append({"model": "Logistic-Hazard", **settings, "validation_brier_365": score,
                        "training_nll": torch.stack(losses).sum().item() / len(x_train)})
            if score < best[0]:
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best = (score, state, settings)
            if score < candidate_best:
                candidate_best = score
                stale = 0
            else:
                stale += 1
            if stale >= 15:
                break
    return best[1], best[2]


def predict_classical(model, features):
    return np.stack([curve(HORIZONS) for curve in model.predict_survival_function(features)])


def select_classical(name, candidates, x_train, y_train, x_val, val_weights, log):
    best = (np.inf, None, None)
    for model, settings in candidates:
        model.fit(x_train, y_train)
        score = brier(predict_classical(model, x_val)[:, 1], val_weights)
        log.append({"model": name, **settings, "validation_brier_365": score})
        if score < best[0]:
            best = (score, model, settings)
    return best[1], best[2]


def verify_predictions(prediction, n):
    if (prediction.shape != (n, len(HORIZONS)) or not np.isfinite(prediction).all()
            or (prediction < 0).any() or (prediction > 1).any()
            or (np.diff(prediction, axis=1) > 0).any()):
        raise ValueError("Survival predictions violate shape, range, or monotonicity")


def calibration_groups(prediction, y):
    unique = len(np.unique(prediction))
    if unique == 1:
        group = np.zeros(len(prediction), dtype=int)
    else:
        group = pd.qcut(prediction, 5, labels=False, duplicates="drop")
        if pd.isna(group).all():
            group = np.zeros(len(prediction), dtype=int)
    rows = []
    for label in np.unique(group):
        mask = group == label
        subset = y[mask]
        at_risk = int((subset["time"] >= CALIBRATION_DAY).sum())
        row = {"group": int(label) + 1, "n": int(mask.sum()), "at_risk_365": at_risk,
               "mean_predicted": float(prediction[mask].mean())}
        if not at_risk:
            rows.append({**row, "status": "no follow-up at day 365"})
            continue
        time, survival, ci = kaplan_meier_estimator(
            subset["event"], subset["time"], conf_type="log-log")
        index = np.searchsorted(time, CALIBRATION_DAY, side="right") - 1
        estimate, lower, upper = (1., 1., 1.) if index < 0 else (
            survival[index], ci[0, index], ci[1, index])
        rows.append({**row, "km_survival": estimate, "ci_lower": lower, "ci_upper": upper,
                     "status": "ok" if at_risk >= 20 else "low follow-up support"})
    return pd.DataFrame(rows)


def plot_calibration(groups_by_model, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), layout="constrained", sharey=True)
    valid_groups = pd.concat(groups_by_model.values())
    columns = ["mean_predicted", "ci_lower"]
    lower_bound = max(0., np.floor(valid_groups.reindex(columns=columns).min().min() * 10) / 10 - 0.05)
    for ax, (name, groups) in zip(axes, groups_by_model.items()):
        ax.plot([lower_bound, 1], [lower_bound, 1], "--", color="0.55", linewidth=1)
        supported = groups.reindex(columns=[
            "mean_predicted", "km_survival", "ci_lower", "ci_upper", "n",
        ]).dropna(subset=["km_survival"])
        for index, row in enumerate(supported.itertuples()):
            ax.errorbar(row.mean_predicted, row.km_survival, fmt="o", color="#174974", capsize=3,
                        yerr=[[row.km_survival - row.ci_lower], [row.ci_upper - row.km_survival]])
            above = index % 2 == 0
            ax.annotate(f"n={row.n}", (row.mean_predicted, row.ci_upper if above else row.ci_lower),
                        xytext=(-10 if above else 10, 4 if above else -4), textcoords="offset points",
                        ha="center", va="bottom" if above else "top", fontsize=8)
        ax.set(title=name, xlabel="Mean predicted survival",
               xlim=(lower_bound, 1.01), ylim=(lower_bound, 1.01),
               aspect="equal")
    axes[0].set_ylabel("Kaplan–Meier survival (95% CI)")
    fig.suptitle("TCGA-CDR test set | 365-day calibration")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train diagnosis-time survival models on TCGA-CDR.")
    parser.add_argument("--data", type=Path, default=WORKBOOK, help="official TCGA-CDR workbook")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "tcga-cdr")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--audit-only", action="store_true", help="save eligibility and follow-up without fitting")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    out, seed = args.output, args.seed
    if (out / "metrics.csv").exists():
        parser.error(f"{out} already contains evaluated models; use --output for a new run")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(max(1, args.jobs))
    x, y, source_summary, audit = load_cohort(args.data)
    partitions = split_cohort(x, y, seed)
    train, val, test = (partitions[name] for name in ("train", "validation", "test"))
    censoring = CensoringDistributionEstimator().fit(y[train])
    (out / "models").mkdir(parents=True, exist_ok=True)
    max_train = y["time"][train].max()
    if max_train <= HORIZONS[-1]:
        raise ValueError("Training follow-up does not extend past the prediction horizons")
    boundaries = np.r_[HORIZONS, np.arange(730, max_train, 182), max_train]
    audit.update({
        "test_row_positions_sha256": test_split_hash(test),
        "split_seed": seed, "split_stratification": ["type", "OS"],
        "feature_missing_counts": x.isna().sum().to_dict(),
        "splits": {}, "boundaries_days": boundaries.tolist(),
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "python": platform.python_version(),
        "versions": {p: version(p) for p in [
            "torch", "numpy", "pandas", "scikit-learn", "scikit-survival", "joblib", "matplotlib", "openpyxl"]},
    })
    for label, indices in {"all": np.arange(len(y)), **partitions}.items():
        subset = y[indices]
        deaths = int(subset["event"].sum())
        audit["splits"][label] = {
            "n": len(indices), "deaths": deaths, "right_censored": len(indices) - deaths,
            "min_followup_days": float(subset["time"].min()),
            "max_followup_days": float(subset["time"].max()),
            "followup": [followup(subset, day, censoring) for day in HORIZONS],
        }
    write_json(out / "cohort_audit.json", audit)
    cancer_followup(source_summary, test).to_csv(out / "followup_by_cancer.csv", index=False)
    if args.audit_only:
        return
    print(f"Training device: {device} ({audit['gpu'] or 'CPU'}); split: "
          f"{len(train)} train / {len(val)} validation / {len(test)} test", flush=True)
    preprocessor = make_preprocessor().fit(x.iloc[train])
    x_train, x_val = (preprocessor.transform(x.iloc[i]) for i in (train, val))
    val_weights, status = brier_weights(y[val], CALIBRATION_DAY, censoring)
    if val_weights is None:
        raise ValueError(f"Cannot select by validation Brier: {status}")
    log = []
    state, neural_settings = select_neural(
        x_train, y[train], x_val, val_weights, boundaries, device, seed, log)
    neural = LogisticHazard(x_train.shape[1], len(boundaries)).to(device)
    neural.load_state_dict(state)
    print(f"Selected Logistic-Hazard: {neural_settings}", flush=True)
    cox, cox_settings = select_classical(
        "Penalized Cox", [(CoxPHSurvivalAnalysis(alpha=a, ties="efron"), {"alpha": a})
                          for a in (0.1, 1., 10., 100.)],
        x_train, y[train], x_val, val_weights, log)
    print(f"Selected penalized Cox: {cox_settings}", flush=True)
    forest_candidates = []
    for depth, leaf in [(5, 25), (8, 25), (10, 12), (12, 8)]:
        settings = {"max_depth": depth, "min_samples_leaf": leaf, "n_estimators": 100}
        forest_candidates.append((RandomSurvivalForest(
            **settings, random_state=seed, n_jobs=args.jobs), settings))
    forest, forest_settings = select_classical(
        "Random Survival Forest", forest_candidates, x_train, y[train], x_val, val_weights, log)
    print(f"Selected random survival forest: {forest_settings}", flush=True)
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    write_json(out / "selected_settings.json", {
        "Logistic-Hazard": neural_settings, "Penalized Cox": cox_settings,
        "Random Survival Forest": forest_settings,
    })
    joblib.dump(preprocessor, out / "preprocessing.joblib")
    torch.save({"state_dict": state, "n_features": x_train.shape[1],
                "boundaries_days": boundaries.tolist(), "settings": neural_settings},
               out / "models" / "logistic_hazard.pt")
    joblib.dump(cox, out / "models" / "cox.joblib", compress=3)
    joblib.dump(forest, out / "models" / "rsf.joblib", compress=3)

    y_test = y[test]
    x_all = preprocessor.transform(x)
    predictions = {
        "Logistic-Hazard": predict_neural(
            neural, torch.as_tensor(x_all, dtype=torch.float32, device=device)),
        "Penalized Cox": predict_classical(cox, x_all),
        "Random Survival Forest": predict_classical(forest, x_all),
    }
    metrics, groups = [], {}
    for name, all_predictions in predictions.items():
        verify_predictions(all_predictions, len(y))
        prediction = all_predictions[test]
        rows = []
        for column, day in enumerate(HORIZONS):
            weights, status = brier_weights(y_test, day, censoring)
            rows.append({"metric": "IPCW Brier", "day": day, "status": status,
                         "value": None if weights is None else brier(prediction[:, column], weights)})
        counts = followup(y_test, CALIBRATION_DAY, censoring)
        score = None
        status = "ok"
        if counts["censoring_survival_train"] > 0 and counts["observed_past_day"]:
            try:
                score = concordance_index_ipcw(
                    y[train], y_test, 1 - prediction[:, 1], tau=CALIBRATION_DAY)[0]
                if not np.isfinite(score):
                    score, status = None, "no weighted comparable pairs"
                elif counts["censoring_survival_train"] < 0.05 or min(
                    counts["deaths_by_day"] - counts["deaths_on_day"], counts["observed_past_day"]
                ) < 20:
                    status = "low follow-up support"
            except ValueError as exc:
                status = str(exc)
        else:
            status = "insufficient follow-up or zero training censoring survival"
        rows.append({"metric": "Uno concordance", "day": CALIBRATION_DAY,
                     "value": score, "status": status})
        groups[name] = calibration_groups(prediction[:, 1], y_test)
        valid = groups[name].reindex(columns=["km_survival", "mean_predicted", "n"]).dropna()
        cal_error = None if len(valid) != len(groups[name]) else float(np.average(
            (valid.km_survival - valid.mean_predicted).abs(), weights=valid.n))
        cal_status = "ok" if groups[name]["status"].eq("ok").all() else "limited group follow-up"
        rows.append({"metric": "Grouped absolute calibration error", "day": CALIBRATION_DAY,
                     "value": cal_error, "status": cal_status})
        metrics.extend({"model": name, **row} for row in rows)

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.concat(groups, names=["model"]).reset_index(level=0).to_csv(
        out / "calibration_365.csv", index=False)
    plot_calibration(groups, out / "calibration_365.png")
    write_json(out / "prediction_checks.json", {
        name: {"patients_checked": len(y), "finite_bounded_nonincreasing": True}
        for name in predictions
    })
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
