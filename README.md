# Cancer Survival Lab

This project estimates all-cause survival probabilities **183, 365, and 548 days after initial cancer diagnosis**. The primary model is a PyTorch **Logistic-Hazard Neural Network**, with penalized Cox proportional hazards regression and Random Survival Forest as baselines. Evaluation is patient-level internal validation on one held-out split.

## Held-out results

The eligible cohort includes **7,160 patients across 21 cancer types**. Seed 2026 produced **4,296 training, 1,432 validation, and 1,432 test patients**. The test set has 591 observed deaths and 841 right-censored patients across the available follow-up.

### Pooled survival probability prediction

| Model | IPCW Brier, 183 days | IPCW Brier, 365 days | IPCW Brier, 548 days | Grouped calibration error, 365 days |
|---|---:|---:|---:|---:|
| Logistic-Hazard | **0.06132** | **0.11912** | **0.15670** | **0.01585** |
| Penalized Cox | 0.06218 | 0.12032 | 0.15819 | 0.01954 |
| Random Survival Forest | 0.06166 | 0.12008 | 0.16058 | 0.03354 |

Logistic-Hazard had the lowest observed Brier score at all three horizons and the lowest observed grouped 12-month calibration error. The grouped calibration comparison is descriptive. [Saved metrics](artifacts/tcga-cdr/metrics.csv)

### Pooled risk ranking

Random Survival Forest had the highest observed 365-day Uno concordance (**0.69881**), followed by Logistic-Hazard (**0.69535**) and penalized Cox (**0.68558**). The paired intervals for both concordance differences include zero. Pooled concordance can reflect prognosis differences between cancer types.

### Paired test-set bootstrap

Differences are **Logistic-Hazard minus baseline**. Negative Brier differences and positive Uno C differences favor Logistic-Hazard. Each of the 2,000 replicates resampled the same 1,432 test positions across models with replacement. Fitted models and training-derived censoring weights were held fixed. The pointwise 95% percentile intervals represent test-sample uncertainty conditional on the fits. All 2,000 replicates were valid for every comparison.

| Metric | vs. Penalized Cox, difference [95% CI] | vs. Random Survival Forest, difference [95% CI] |
|---|---:|---:|
| IPCW Brier, 183 days | -0.000865 [-0.001670, -0.000033] | -0.000343 [-0.001497, +0.000738] |
| IPCW Brier, 365 days | -0.001198 [-0.002692, +0.000310] | -0.000966 [-0.003131, +0.001225] |
| IPCW Brier, 548 days | -0.001489 [-0.003416, +0.000542] | -0.003877 [-0.006931, -0.000699] |
| Uno concordance, 365 days | +0.009770 [-0.002960, +0.021492] | -0.003455 [-0.020628, +0.012252] |

The Brier intervals favor Logistic-Hazard over Cox at 183 days and over the forest at 548 days. The other Brier differences and both concordance differences are uncertain because their intervals include zero. [Paired bootstrap results](artifacts/tcga-cdr/bootstrap_differences.csv)

### Within-cancer risk ranking

Within each cancer type, Uno concordance uses only pairs from that type and a censoring distribution estimated from its training patients. A type is reported with at least 10 test deaths strictly before day 365, at least 10 test observations past it, and training censoring survival of at least 0.05. Nine of 21 types qualified. The remaining 12 had too few deaths or too few observations past day 365.

| Cancer type | Test n | Deaths before 365 days | Observed past 365 days | Logistic-Hazard | Penalized Cox | Random Survival Forest |
|---|---:|---:|---:|---:|---:|---:|
| BLCA | 81 | 12 | 63 | 0.606 | 0.606 | 0.595 |
| COAD | 91 | 13 | 62 | 0.691 | 0.691 | 0.623 |
| GBM | 119 | 51 | 58 | 0.704 | 0.704 | 0.691 |
| HNSC | 106 | 18 | 82 | 0.524 | 0.524 | 0.550 |
| LAML | 37 | 17 | 17 | 0.684 | 0.688 | 0.759 |
| LIHC | 75 | 12 | 48 | 0.584 | 0.584 | 0.613 |
| LUAD | 103 | 10 | 88 | 0.519 | 0.519 | 0.532 |
| LUSC | 100 | 15 | 69 | 0.479 | 0.479 | 0.460 |
| STAD | 88 | 16 | 61 | 0.538 | 0.538 | 0.568 |

Age is the only input that varies within a cancer type. The observed within-type concordance ranged from near chance to moderate or stronger ranking, and similar scores can result when models order patients similarly by age. These subgroup estimates are descriptive. [All within-type scores and support counts](artifacts/tcga-cdr/within_type_concordance.csv)

### Follow-up and calibration

| Day | Deaths by day | Censored strictly before day | Censored on day | At risk immediately before day |
|---:|---:|---:|---:|---:|
| 183 | 95 | 82 | 2 | 1,257 |
| 365 | 212 | 148 | 2 | 1,074 |
| 548 | 312 | 274 | 1 | 847 |

A patient who dies on the horizon day appears in both the death count and the risk set. Test follow-up supported all reported pooled horizons. The cancer-specific audit reports counts for all source cases, eligible cases, and the held-out test subset. Some individual cancer strata have few events, so these counts should not be read as cancer-specific model validations. [Follow-up by cancer type](artifacts/tcga-cdr/followup_by_cancer.csv)

![TCGA-CDR held-out 365-day Kaplan-Meier calibration for all three models](artifacts/tcga-cdr/calibration_365.png)

The plot compares mean predicted survival with Kaplan-Meier survival within groups formed from predicted survival quintiles. Labels show group sizes. Bars show pointwise 95% log-log Greenwood intervals. Grouped calibration error is the size-weighted mean absolute gap. [Calibration groups](artifacts/tcga-cdr/calibration_365.csv)

## Source and eligibility

The workbook `TCGA-CDR-SupplementalTableS1.xlsx` comes from NCI's PanCanAtlas publication page. Its MD5 matches the official manifest. The `TCGA-CDR_Notes` data dictionary identifies `OS=1` as death from any cause and `OS=0` as alive at the end of available follow-up. `OS.time` is in days. The authors define time zero as initial diagnosis, with follow-up ending at death or last known contact. [NCI PanCanAtlas](https://gdc.cancer.gov/about-data/publications/pancanatlas) / [Official workbook manifest](https://gdc.cancer.gov/system/files/public/file/PanCan-Clinical_Open_GDC-Manifest_1.txt) / [Liu et al., Table 3 and STAR Methods](https://iris.uniroma1.it/retrieve/e383531b-7deb-15e8-e053-a505fe0a3de9/Liu_An-integrated-TCGA_2018.pdf)

The workbook contains **11,160 unique valid patient barcodes** across 33 cancer types, with zero missing, malformed, or duplicate IDs. Nine rows lack `OS`, and 66 lack `OS.time`. Eligibility was fixed before fitting:

1. Keep cancers with an unstarred OS recommendation in Table 3. Exclude CHOL because its Table 3 comment explicitly warns about small OS sample size. Exclude SKCM because the cohort includes many later metastatic samples, which makes selection at initial diagnosis difficult to interpret. This removes 3,902 rows.
2. Exclude the 52 flagged redacted rows among the remaining cancers.
3. Exclude 46 rows with missing or invalid outcomes after the first two steps. Retain right-censored cases, including day-zero censorings, and retain day-zero deaths.

**Included cancer types:** ACC, BLCA, CESC, COAD, ESCA, GBM, HNSC, KIRC, KIRP, LAML, LIHC, LUAD, LUSC, MESO, OV, PAAD, SARC, STAD, UCEC, UCS, and UVM. [Cohort and split audit](artifacts/tcga-cdr/cohort_audit.json)

The prediction time is initial diagnosis. The only predictors are `age_at_initial_pathologic_diagnosis` and cancer `type`. Stage and grade were omitted because their availability at time zero is not consistently verified across cancers. Patient IDs, follow-up, recurrence, treatment and survival-derived fields are excluded from model inputs.

## Training and evaluation

Each cancer-type and death-status stratum contributes to the same 60/20/20 split for all models. The training-only transformer median-imputes and standardizes age and one-hot encodes cancer type. Model settings are selected on validation IPCW Brier at day 365. The held-out data are used for final evaluation.

- **Logistic-Hazard** uses 32 hidden units, ReLU, dropout 0.1, and AdamW. It selects a learning rate, weight decay, and epoch by validation score. The first interval boundaries are 183, 365, and 548 days, followed by 182-day steps through maximum training follow-up. Deaths on a boundary belong to the interval that ends there, with day zero included in the first interval. A censored patient contributes survival through completed intervals. Survival is the cumulative product of conditional survival probabilities. The selected checkpoint was epoch 49, trained on an NVIDIA GeForce RTX 3060 using CUDA.
- **Penalized Cox** uses ridge regularization and Efron tie handling. The selected penalty was 1.0.
- **Random Survival Forest** uses 100 trees. The selected maximum depth was 8 and minimum leaf size was 25.

Uno concordance uses `1 - S(365)` and deaths strictly before 365 days. IPCW Brier uses a marginal reverse Kaplan-Meier censoring distribution estimated on the training split. Its interpretation depends on independent censoring, which can be restrictive in a pooled cancer cohort. All patients passed the probability bounds and monotonicity checks. [Training log](artifacts/tcga-cdr/training_log.csv) / [Selected settings](artifacts/tcga-cdr/selected_settings.json) / [Prediction checks](artifacts/tcga-cdr/prediction_checks.json)

## Run locally

Use Python 3.10. From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --audit-only --output data/reproduction
.\.venv\Scripts\python.exe train.py --output data/reproduction
.\.venv\Scripts\python.exe bootstrap.py --artifacts data/reproduction --verify-only
```

### Open the research app

To use the existing local fits, run the following command and open `http://127.0.0.1:8765/` on the same machine:

```powershell
.\.venv\Scripts\python.exe app.py
```

The app reads the published aggregate reports and looks for `artifacts/tcga-cdr/models/logistic_hazard.pt` and `artifacts/tcga-cdr/preprocessing.joblib` locally. A fresh clone needs a trusted local copy of both fitted files to use the original predictor. To fit your own local artifacts, run the training commands above, then run the following commands. This serves predictions and evaluation from the same newly fitted run.

```powershell
.\.venv\Scripts\python.exe bootstrap.py --artifacts data/reproduction --within-type-output data/reproduction/within_type_concordance.csv
.\.venv\Scripts\python.exe app.py --artifacts data/reproduction
```

On Linux or macOS, use `.venv/bin/python`. For CUDA on Windows, install PyTorch with `-m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121` before the requirements. The two baselines run on CPU. Pass `--device cpu` to train the neural network on CPU.

The training script downloads the official workbook if it is absent from `data/` and checks the manifest checksum before opening it. Use `--data PATH` for a local copy. To check the published run and its local checkpoints, run `bootstrap.py --verify-only`. The saved run was verified on the original RTX 3060 CUDA device, with a maximum absolute metric difference of about `8.7e-17`. The verification audit records the workbook and test-split hashes, model settings, and per-metric differences. CPU fallback allows a small neural concordance tolerance for differences around near-tied scores. [Verification audit](artifacts/tcga-cdr/verification.json)

To reproduce all supplementary analyses from the published local checkpoints, pass new output paths so the published files are preserved:

```powershell
.\.venv\Scripts\python.exe bootstrap.py --bootstrap-output data/bootstrap_differences.csv --within-type-output data/within_type_concordance.csv --verification-output data/verification.json
```

[Training script](train.py) / [Eligibility and loader](cohort.py) / [Verification script](bootstrap.py) / [Dependencies](requirements.txt)

The workbook and fitted checkpoints are Git-ignored. Patient-level predictions are kept in memory. Published outputs contain aggregate results only.
