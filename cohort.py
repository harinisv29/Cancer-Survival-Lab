"""Load the original TCGA-CDR workbook and define eligibility before model fitting."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sksurv.util import Surv


ROOT = Path(__file__).resolve().parent
SOURCE = "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81?download=true"
MANIFEST_MD5 = "a4591b2dcee39591f59e5e25a6ce75fa"
WORKBOOK = ROOT / "data" / "TCGA-CDR-SupplementalTableS1.xlsx"
PAPER = "https://doi.org/10.1016/j.cell.2018.02.052"
NUMERIC = ["age_at_initial_pathologic_diagnosis"]
CATEGORICAL = ["type"]
FEATURES = NUMERIC + CATEGORICAL
OS_RECOMMENDED = frozenset(
    "ACC BLCA CESC CHOL COAD ESCA GBM HNSC KIRC KIRP LAML LIHC LUAD LUSC MESO OV PAAD "
    "SARC SKCM STAD UCEC UCS UVM".split())
OS_CAUTION = frozenset("BRCA KICH LGG PRAD READ THCA".split())
OS_NOT_RECOMMENDED = frozenset("DLBC PCPG TGCT THYM".split())
ADDITIONAL_EXCLUSIONS = {
    "CHOL": "Table 3 explicitly warns that the sample is too small for OS.",
    "SKCM": "Many samples represent later metastases, compromising diagnosis-time cohort alignment.",
}


def validate_workbook(payload):
    if hashlib.md5(payload).hexdigest() != MANIFEST_MD5:
        raise ValueError("Workbook does not match the official NCI GDC manifest")


def load_cohort(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=60) as response:
            payload = response.read()
        validate_workbook(payload)
        temporary = path.with_suffix(".download")
        temporary.write_bytes(payload)
        temporary.replace(path)
    payload = path.read_bytes()
    validate_workbook(payload)

    with pd.ExcelFile(path) as workbook:
        data = pd.read_excel(workbook, sheet_name="TCGA-CDR")
        notes = pd.read_excel(workbook, sheet_name="TCGA-CDR_Notes", header=None)
    flat_notes = [str(value) for value in notes.to_numpy().ravel() if pd.notna(value)]
    definitions = {key: next((note for note in flat_notes if note.startswith(key + ":")), "")
                   for key in ("OS", "OS.time")}
    if ("1 for death from any cause, 0 for alive" not in definitions["OS"]
            or "overall survival time in days" not in definitions["OS.time"]):
        raise ValueError("Could not verify OS and OS.time in TCGA-CDR_Notes")
    if len(data) != 11160 or set(data["type"]) != OS_RECOMMENDED | OS_CAUTION | OS_NOT_RECOMMENDED:
        raise ValueError("Unexpected patient count or cancer types in TCGA-CDR")

    ids = data["bcr_patient_barcode"].astype("string").str.strip().str.upper()
    id_audit = {
        "missing": int(ids.isna().sum()),
        "malformed_nonmissing": int((ids.notna() & ~ids.str.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", na=False)).sum()),
        "duplicate_rows_beyond_first": int(ids.dropna().duplicated().sum()),
        "unique_nonmissing": int(ids.nunique()),
    }
    if any(id_audit[key] for key in ("missing", "malformed_nonmissing", "duplicate_rows_beyond_first")):
        raise ValueError(f"Expected one valid unique patient barcode per workbook row: {id_audit}")
    event = pd.to_numeric(data["OS"], errors="coerce")
    time = pd.to_numeric(data["OS.time"], errors="coerce")
    has_outcome = event.isin([0, 1]) & np.isfinite(time) & time.ge(0)
    cancer_eligible = data["type"].isin(OS_RECOMMENDED - ADDITIONAL_EXCLUSIONS.keys())
    if not set(data["Redaction"].dropna()).issubset({"Redacted"}):
        raise ValueError("Unrecognized redaction state")
    redacted = data["Redaction"].eq("Redacted")
    eligible = cancer_eligible & ~redacted & has_outcome
    x = data.loc[eligible, FEATURES].copy().reset_index(drop=True)
    x[NUMERIC[0]] = pd.to_numeric(x[NUMERIC[0]], errors="coerce")
    y = Surv.from_arrays(event[eligible].eq(1), time[eligible])

    source_summary = data[["type"]].assign(
        OS=event, time=time, valid_outcome=has_outcome, redacted=redacted, eligible=eligible)
    audit = {
        "dataset": "TCGA-CDR", "source": SOURCE,
        "workbook_sha256": hashlib.sha256(payload).hexdigest(), "gdc_manifest_md5": MANIFEST_MD5,
        "records_loaded": len(data), "source_cancer_types": int(data["type"].nunique()),
        "patient_id_audit": id_audit,
        "source_outcome_audit": {
            "missing_os": int(data["OS"].isna().sum()),
            "missing_os_time": int(data["OS.time"].isna().sum()),
            "missing_either": int(data[["OS", "OS.time"]].isna().any(axis=1).sum()),
            "invalid_nonmissing_pair": int((data[["OS", "OS.time"]].notna().all(axis=1) & ~has_outcome).sum()),
        },
        "endpoint": {"origin": "initial diagnosis", "unit": "days", "dictionary": definitions,
                     "censoring": "alive at last known contact", "methods": PAPER},
        "eligibility": {
            "table_3_recommended": sorted(OS_RECOMMENDED), "table_3_caution": sorted(OS_CAUTION),
            "table_3_not_recommended": sorted(OS_NOT_RECOMMENDED),
            "additional_type_exclusions": ADDITIONAL_EXCLUSIONS,
            "excluded_cancer_type": int((~cancer_eligible).sum()),
            "excluded_redaction_after_type_filter": int((cancer_eligible & redacted).sum()),
            "excluded_invalid_outcome_after_type_and_redaction_filters": int(
                (cancer_eligible & ~redacted & ~has_outcome).sum()),
            "total_redacted_source_rows": int(redacted.sum()),
            "included": len(x), "included_cancer_types": sorted(x["type"].unique()),
            "day_zero_deaths": int((y["event"] & (y["time"] == 0)).sum()),
            "day_zero_censored": int((~y["event"] & (y["time"] == 0)).sum()),
        },
        "prediction_time": "initial diagnosis",
        "features": FEATURES,
        "excluded_input_columns": [column for column in data.columns if column not in FEATURES],
    }
    return x, y, source_summary, audit
