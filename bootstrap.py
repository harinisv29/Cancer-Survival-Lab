"""Verify the completed TCGA-CDR run and optionally bootstrap its fixed test predictions."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import train as run
from cohort import FEATURES, WORKBOOK


NEURAL = "Logistic-Hazard"
COX = "Penalized Cox"
FOREST = "Random Survival Forest"
CALIBRATION_ERROR = "Grouped absolute calibration error"
REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
MIN_TYPE_CASES_AND_CONTROLS = 10


def verify_run(artifacts, data):
    audit = json.loads((artifacts / "cohort_audit.json").read_text(encoding="utf-8"))
    settings = json.loads((artifacts / "selected_settings.json").read_text(encoding="utf-8"))
    if audit["dataset"] != "TCGA-CDR" or audit["features"] != FEATURES:
        raise ValueError("The audit inputs differ from the TCGA-CDR pipeline")
    for package in ("numpy", "pandas", "scikit-learn", "scikit-survival", "openpyxl"):
        if version(package) != audit["versions"][package]:
            raise ValueError(f"{package} differs from the completed run; install requirements.txt")
    x, y, source_summary, source_audit = run.load_cohort(data)
    if source_audit["workbook_sha256"] != audit["workbook_sha256"]:
        raise ValueError("Workbook hash differs from the fitted run")
    if source_audit["eligibility"] != audit["eligibility"]:
        raise ValueError("Reconstructed eligibility differs from the fitted run")
    seed = audit["split_seed"]
    partitions = run.split_cohort(x, y, seed)
    train, validation, test = (partitions[name] for name in ("train", "validation", "test"))
    for name, indices in partitions.items():
        saved_split = audit["splits"][name]
        if len(indices) != saved_split["n"] or y["event"][indices].sum() != saved_split["deaths"]:
            raise ValueError(f"{name} split size differs from the completed run")
    if run.test_split_hash(test) != audit["test_row_positions_sha256"]:
        raise ValueError("Test row positions differ from the verified original split")
    saved_followup = pd.read_csv(artifacts / "followup_by_cancer.csv")
    pd.testing.assert_frame_equal(run.cancer_followup(source_summary, test), saved_followup)

    preprocessing = joblib.load(artifacts / "preprocessing.joblib")
    np.testing.assert_array_equal(preprocessing.feature_names_in_, FEATURES)
    reference = run.make_preprocessor().fit(x.iloc[train])
    transformed = preprocessing.transform(x)
    np.testing.assert_array_equal(preprocessing.get_feature_names_out(),
                                  reference.get_feature_names_out())
    np.testing.assert_allclose(transformed, reference.transform(x), rtol=0, atol=1e-12)

    checkpoint = torch.load(artifacts / "models" / "logistic_hazard.pt",
                            map_location="cpu", weights_only=True)
    if (checkpoint["boundaries_days"] != audit["boundaries_days"]
            or checkpoint["settings"] != settings[NEURAL]):
        raise ValueError("The neural checkpoint grid or settings differ from the completed run")
    device = torch.device("cuda" if audit["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    neural = run.LogisticHazard(checkpoint["n_features"], len(checkpoint["boundaries_days"])).to(device)
    neural.load_state_dict(checkpoint["state_dict"])
    cox = joblib.load(artifacts / "models" / "cox.joblib")
    forest = joblib.load(artifacts / "models" / "rsf.joblib")
    for name, model in ((COX, cox), (FOREST, forest)):
        if any(model.get_params()[key] != value for key, value in settings[name].items()):
            raise ValueError(f"Stored {name} settings differ from the completed run")
    if cox.ties != "efron" or forest.random_state != seed:
        raise ValueError("Unexpected Cox tie handling or forest seed")
    predictions = {
        NEURAL: run.predict_neural(
            neural, torch.as_tensor(transformed, dtype=torch.float32, device=device)),
        COX: run.predict_classical(cox, transformed),
        FOREST: run.predict_classical(forest, transformed),
    }
    for values in predictions.values():
        run.verify_predictions(values, len(y))
    y_train, y_test = y[train], y[test]
    censoring = run.CensoringDistributionEstimator().fit(y_train)
    for counts in audit["splits"]["test"]["followup"]:
        actual = run.followup(y_test, counts["day"], censoring)
        np.testing.assert_allclose(list(actual.values()), [counts[key] for key in actual],
                                   rtol=0, atol=1e-12)
    val_weights, status = run.brier_weights(y[validation], run.CALIBRATION_DAY, censoring)
    if status != "ok":
        raise ValueError("Original validation Brier score is unsupported")
    log = pd.read_csv(artifacts / "training_log.csv")
    for name, values in predictions.items():
        model_log = log.loc[log["model"].eq(name)]
        best = model_log.loc[model_log["validation_brier_365"].idxmin()]
        if any(best[key] != value for key, value in settings[name].items()):
            raise ValueError(f"{name} settings do not match its validation log minimum")
        np.testing.assert_allclose(run.brier(values[validation, 1], val_weights),
                                   best["validation_brier_365"], rtol=0, atol=1e-7)

    weights = [run.brier_weights(y_test, day, censoring) for day in run.HORIZONS]
    if any(status != "ok" for _, status in weights):
        raise ValueError("One or more original test Brier scores are unsupported")
    predictions = {name: values[test] for name, values in predictions.items()}
    metrics_path = artifacts / "metrics.csv"
    metrics = pd.read_csv(metrics_path).set_index(["model", "metric", "day"])
    saved_groups = pd.read_csv(artifacts / "calibration_365.csv")
    metric_differences = []
    for name, values in predictions.items():
        groups = run.calibration_groups(values[:, 1], y_test)
        reference_groups = saved_groups.loc[saved_groups["model"].eq(name)].drop(columns="model")
        pd.testing.assert_frame_equal(groups, reference_groups.reset_index(drop=True), atol=1e-7, rtol=0)
        observed = {
            ("Uno concordance", 365): run.concordance_index_ipcw(
                y_train, y_test, 1 - values[:, 1], tau=365)[0],
            (CALIBRATION_ERROR, 365): np.average(
                (groups.km_survival - groups.mean_predicted).abs(), weights=groups.n),
        }
        for column, (weighted, _) in enumerate(weights):
            observed["IPCW Brier", run.HORIZONS[column]] = run.brier(values[:, column], weighted)
        for (metric, day), value in observed.items():
            saved = metrics.loc[(name, metric, day)]
            if saved.status != "ok":
                raise ValueError(f"Unexpected recorded metric status for {name}, {metric}, {day}")
            cross_device_uno = (name == NEURAL and metric == "Uno concordance"
                                and audit["device"] != device.type)
            tolerance = 1e-5 if cross_device_uno else 1e-7
            np.testing.assert_allclose(value, saved.value, rtol=0, atol=tolerance)
            metric_differences.append({
                "model": name, "metric": metric, "day": int(day),
                "saved": float(saved.value), "recomputed": float(value),
                "difference_recomputed_minus_saved": float(value - saved.value),
            })
            if cross_device_uno and abs(value - saved.value) > 1e-7:
                print(f"Neural Uno C differs by {value - saved.value:+.2g} on {device.type}; "
                      "near-tied risk scores can round differently across devices.")
    verification = {
        "dataset": "TCGA-CDR", "test_patients": len(test), "split_seed": seed,
        "workbook_sha256": source_audit["workbook_sha256"],
        "test_row_positions_sha256": run.test_split_hash(test),
        "neural_inference_device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "model_settings": settings, "metric_differences": metric_differences,
        "checks_passed": ["eligibility", "split counts and test positions", "cancer-specific follow-up",
                          "fitted preprocessing", "model settings and validation scores",
                          "bounded nonincreasing predictions", "saved metrics and calibration groups"],
    }
    bootstrap_inputs = (y_train, y_test, censoring, predictions, metrics,
                        [weighted for weighted, _ in weights])
    return bootstrap_inputs, x.iloc[train]["type"], x.iloc[test]["type"], verification


def within_type_concordance(y_train, y_test, train_types, test_types, predictions):
    """Restrict both comparisons and censoring estimates to one cancer type."""
    rows = []
    day = run.CALIBRATION_DAY
    for cancer_type in sorted(test_types.unique()):
        train_mask = train_types.eq(cancer_type).to_numpy()
        test_mask = test_types.eq(cancer_type).to_numpy()
        type_train, type_test = y_train[train_mask], y_test[test_mask]
        cases = int((type_test["event"] & (type_test["time"] < day)).sum())
        controls = int((type_test["time"] > day).sum())
        g_day = None
        if type_train["time"].max() > day:
            censoring = run.CensoringDistributionEstimator().fit(type_train)
            g_day = float(censoring.predict_proba([day])[0])
        status = "ok"
        if min(cases, controls) < MIN_TYPE_CASES_AND_CONTROLS:
            status = "fewer than 10 deaths before day 365 or 10 observations past day 365"
        elif g_day is None or g_day < 0.05:
            status = "insufficient training censoring support at day 365"
        for model, survival in predictions.items():
            score = None
            model_status = status
            if status == "ok":
                try:
                    value = run.concordance_index_ipcw(
                        type_train, type_test, 1 - survival[test_mask, 1], tau=day)[0]
                    if np.isfinite(value):
                        score = float(value)
                    else:
                        model_status = "no finite weighted comparable-pair score"
                except ValueError as exc:
                    model_status = str(exc)
            rows.append({
                "cancer_type": cancer_type, "model": model, "day": day,
                "n_train": len(type_train), "n_test": len(type_test),
                "test_deaths_all_followup": int(type_test["event"].sum()),
                "test_deaths_before_day_365": cases, "test_observed_past_day_365": controls,
                "training_censoring_survival_365": g_day,
                "uno_concordance_within_type": score, "status": model_status,
            })
    return pd.DataFrame(rows)


def bootstrap(y_train, y_test, censoring, predictions, metrics, weighted_outcomes):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_test)
    draws = rng.integers(n, size=(REPLICATES, n))
    frequency = np.stack([np.bincount(draw, minlength=n) for draw in draws]).astype(float)
    event, time = y_test["event"], y_test["time"]
    anchors = event & (time < run.CALIBRATION_DAY)
    anchor_time = time[anchors, None]
    comparable = (time > anchor_time) | ((time == anchor_time) & ~event)
    weights = censoring.predict_ipcw(y_test[anchors])[:, None] ** 2
    weighted_pairs = comparable * weights
    anchor_frequency = frequency[:, anchors]

    def sum_weighted_pairs(pair_values):
        # Each original pair occurs once for every combination of its resampled copies.
        return np.einsum("ij,ij->i", frequency @ pair_values.T, anchor_frequency)

    denominator = sum_weighted_pairs(weighted_pairs)
    scores = {}
    for name, values in predictions.items():
        risk = 1 - values[:, 1]
        difference = risk[anchors, None] - risk
        pair_credit = np.where(np.abs(difference) <= 1e-8, 0.5, difference > 0)
        numerator = sum_weighted_pairs(weighted_pairs * pair_credit)
        concordance = np.full(REPLICATES, np.nan)
        np.divide(numerator, denominator, out=concordance, where=denominator > 0)
        scores[name, "Uno concordance", 365] = concordance
        for index, draw in enumerate(draws[:10]):
            direct = run.concordance_index_ipcw(y_train, y_test[draw], risk[draw], tau=365)[0]
            np.testing.assert_allclose(concordance[index], direct, rtol=0, atol=1e-12)

        for column, (day, (controls, brier_weights)) in enumerate(
                zip(run.HORIZONS, weighted_outcomes)):
            contribution = brier_weights * (controls - values[:, column]) ** 2
            score = frequency @ contribution / n
            cases = event & (time <= day)
            score[(frequency[:, cases].sum(axis=1) == 0)
                  | (frequency[:, controls].sum(axis=1) == 0)] = np.nan
            scores[name, "IPCW Brier", day] = score

    rows = []
    endpoints = [("Uno concordance", 365), *(("IPCW Brier", day) for day in run.HORIZONS)]
    for metric, day in endpoints:
        for comparator in (COX, FOREST):
            primary = metrics.loc[(NEURAL, metric, day), "value"]
            baseline = metrics.loc[(comparator, metric, day), "value"]
            differences = scores[NEURAL, metric, day] - scores[comparator, metric, day]
            valid = differences[np.isfinite(differences)]
            lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            rows.append({
                "metric": metric, "day": day, "primary": NEURAL, "comparator": comparator,
                "primary_score": primary, "comparator_score": baseline,
                "difference_primary_minus_comparator": primary - baseline,
                "ci_95_lower": lower, "ci_95_upper": upper,
                "valid_replicates": len(valid), "requested_replicates": REPLICATES,
                "failed_replicates": REPLICATES - len(valid),
                "failure_reason": ("none" if len(valid) == REPLICATES else
                                   "no weighted comparable pairs" if metric == "Uno concordance" else
                                   "no observed case or control in resample"),
                "bootstrap_seed": BOOTSTRAP_SEED,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORKBOOK, help="official TCGA-CDR workbook")
    parser.add_argument("--artifacts", type=Path, default=run.ROOT / "artifacts" / "tcga-cdr")
    parser.add_argument("--bootstrap-output", type=Path, help="write bootstrap results to a new CSV")
    parser.add_argument("--within-type-output", type=Path, help="write within-cancer concordance to a new CSV")
    parser.add_argument("--verification-output", type=Path, help="write verification details to a new JSON")
    parser.add_argument("--verify-only", action="store_true", help="verify without bootstrapping")
    args = parser.parse_args()
    artifacts = args.artifacts
    output = args.bootstrap_output or artifacts / "bootstrap_differences.csv"
    requested = [path for path in (
        None if args.verify_only else output, args.within_type_output, args.verification_output
    ) if path is not None]
    if len({path.resolve() for path in requested}) != len(requested):
        parser.error("Analysis output paths must be distinct")
    for path in requested:
        if path.exists():
            parser.error(f"{path} already exists; choose a new output path")
    with threadpool_limits(limits=4):
        inputs, train_types, test_types, verification = verify_run(artifacts, args.data)
        print("TCGA-CDR: verified saved fits, split sizes, validation scores, all test metrics,"
              " 365-day calibration groups, and all-patient survival constraints.", flush=True)
        if args.verification_output is not None:
            with args.verification_output.open("x", encoding="utf-8") as stream:
                json.dump(verification, stream, indent=2, allow_nan=False)
                stream.write("\n")
        if args.within_type_output is not None:
            within_type = within_type_concordance(inputs[0], inputs[1], train_types, test_types, inputs[3])
            within_type.to_csv(args.within_type_output, index=False, mode="x")
            supported = within_type.loc[within_type["status"].eq("ok"), "cancer_type"].nunique()
            print(f"Within-type Uno C supported for {supported} of {test_types.nunique()} cancer types.")
        if not args.verify_only:
            results = bootstrap(*inputs)
            results.to_csv(output, index=False, mode="x")
            print(results.to_string(index=False))


if __name__ == "__main__":
    main()
