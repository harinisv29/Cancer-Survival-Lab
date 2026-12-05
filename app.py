"""Serve Cancer Survival Lab on the local machine."""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock

import joblib
import pandas as pd
import torch

from cohort import FEATURES, ROOT
from train import HORIZONS, LogisticHazard


CANCER_NAMES = {
    "ACC": "Adrenocortical carcinoma",
    "BLCA": "Bladder urothelial carcinoma",
    "CESC": "Cervical cancer",
    "COAD": "Colon adenocarcinoma",
    "ESCA": "Esophageal cancer",
    "GBM": "Glioblastoma",
    "HNSC": "Head and neck squamous cell carcinoma",
    "KIRC": "Clear cell kidney cancer",
    "KIRP": "Papillary kidney cancer",
    "LAML": "Acute myeloid leukemia",
    "LIHC": "Hepatocellular carcinoma",
    "LUAD": "Lung adenocarcinoma",
    "LUSC": "Lung squamous cell carcinoma",
    "MESO": "Mesothelioma",
    "OV": "Ovarian serous carcinoma",
    "PAAD": "Pancreatic adenocarcinoma",
    "SARC": "Sarcoma",
    "STAD": "Stomach adenocarcinoma",
    "UCEC": "Endometrial carcinoma",
    "UCS": "Uterine carcinosarcoma",
    "UVM": "Uveal melanoma",
}

WEB_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
REPORT_FILES = {
    "metrics.csv", "calibration_365.png", "calibration_365.csv",
    "bootstrap_differences.csv", "within_type_concordance.csv",
}


class ModelUnavailable(Exception):
    pass


class SurvivalPredictor:
    def __init__(self, artifacts, model_dir, audit):
        self.preprocess_path = artifacts / "preprocessing.joblib"
        self.checkpoint_path = model_dir / "logistic_hazard.pt"
        self.boundaries = audit["boundaries_days"]
        self.cancer_types = set(audit["eligibility"]["included_cancer_types"])
        self.model = None
        self.preprocessor = None
        self.lock = Lock()

    def _load(self):
        if not self.preprocess_path.is_file() or not self.checkpoint_path.is_file():
            raise ModelUnavailable("The fitted preprocessing or neural checkpoint is missing.")
        if self.model is not None:
            return
        try:
            preprocessor = joblib.load(self.preprocess_path)
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            encoder = preprocessor.named_transformers_["categorical"][-1]
            if (list(preprocessor.feature_names_in_) != FEATURES
                    or set(encoder.categories_[0]) != self.cancer_types
                    or checkpoint["boundaries_days"] != self.boundaries):
                raise ValueError("The fitted inputs or time grid differ from the cohort audit")
            model = LogisticHazard(checkpoint["n_features"], len(self.boundaries))
            model.load_state_dict(checkpoint["state_dict"])
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError, TypeError,
                EOFError, UnpicklingError) as exc:
            raise ModelUnavailable("The saved model files could not be loaded.") from exc
        self.preprocessor = preprocessor
        self.model = model.eval()

    def validate(self, payload):
        age, cancer = payload.get("age"), payload.get("cancer_type")
        errors = {}
        if isinstance(age, bool) or not isinstance(age, (float, int)) or not 0 <= age <= 120:
            errors["age"] = "Enter an age from 0 to 120 years."
        if not isinstance(cancer, str) or cancer not in self.cancer_types:
            errors["cancer_type"] = "Choose a supported cancer type."
        return errors

    @torch.inference_mode()
    def predict(self, age, cancer):
        # Only load local model artifacts. Patient inputs are never written to disk.
        with self.lock:
            self._load()
            frame = pd.DataFrame([[age, cancer]], columns=FEATURES)
            features = torch.as_tensor(self.preprocessor.transform(frame), dtype=torch.float32)
            survival = torch.sigmoid(-self.model(features).double()).cumprod(dim=1)[0].tolist()
        if (not all(math.isfinite(p) and 0 <= p <= 1 for p in survival)
                or any(right > left for left, right in zip(survival, survival[1:]))):
            raise ModelUnavailable("The saved model returned an invalid survival curve.")
        horizons = [
            {"day": int(day), "survival": survival[self.boundaries.index(day)]}
            for day in HORIZONS
        ]
        curve = [{"day": 0, "survival": 1.0}, *(
            {"day": int(day), "survival": probability}
            for day, probability in zip(self.boundaries, survival) if day <= HORIZONS[-1]
        )]
        return {"horizons": horizons, "curve": curve}


def make_handler(artifacts, predictor, audit):
    class ExplorerHandler(BaseHTTPRequestHandler):
        def send_content(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, payload):
            self.send_content(status, json.dumps(payload, allow_nan=False).encode("utf-8"),
                              "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/api/cohort":
                cancer_types = [
                    {"code": code, "name": CANCER_NAMES[code]}
                    for code in sorted(predictor.cancer_types, key=CANCER_NAMES.__getitem__)
                ]
                self.send_json(200, {"cancer_types": cancer_types, "test_patients": audit["splits"]["test"]["n"]})
                return
            if self.path in WEB_FILES:
                name, content_type = WEB_FILES[self.path]
                path = ROOT / "web" / name
            elif self.path.startswith("/reports/") and self.path[9:] in REPORT_FILES:
                name = self.path[9:]
                path = artifacts / name
                content_type = "image/png" if name.endswith(".png") else "text/csv; charset=utf-8"
            else:
                self.send_error(404)
                return
            try:
                data = path.read_bytes()
            except OSError:
                self.send_error(404)
                return
            self.send_content(200, data, content_type)

        def do_POST(self):
            if self.path != "/api/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Unexpected request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
            except (ValueError, UnicodeError):
                self.send_json(400, {"message": "Enter an age and choose a cancer type."})
                return
            errors = predictor.validate(payload)
            if errors:
                self.send_json(422, {"errors": errors})
                return
            try:
                result = predictor.predict(payload["age"], payload["cancer_type"])
            except ModelUnavailable as exc:
                self.send_json(503, {"message": str(exc)})
                return
            self.send_json(200, result)

    return ExplorerHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts" / "tcga-cdr")
    parser.add_argument("--model-dir", type=Path, help="override the local neural checkpoint directory")
    args = parser.parse_args()
    audit = json.loads((args.artifacts / "cohort_audit.json").read_text(encoding="utf-8"))
    if audit["dataset"] != "TCGA-CDR" or audit["features"] != FEATURES:
        parser.error("Expected the TCGA-CDR audit and its two diagnosis-time predictors")
    if not set(audit["eligibility"]["included_cancer_types"]).issubset(CANCER_NAMES):
        parser.error("A supported cohort code lacks a display name")
    torch.set_num_threads(1)
    predictor = SurvivalPredictor(args.artifacts, args.model_dir or args.artifacts / "models", audit)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.artifacts, predictor, audit)) as server:
        print(f"Cancer Survival Lab: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
