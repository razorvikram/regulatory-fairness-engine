"""
FastAPI Backend for Regulatory Fairness Dashboard
pip install fastapi uvicorn pandas numpy scikit-learn fairlearn shap requests

Run: uvicorn dashboard_backend:app --reload --port 8000
"""

from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import json, os, subprocess, threading
from pathlib import Path

app = FastAPI(title="Regulatory Fairness Engine API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIT_PATH = Path("audit_mart.json")
engine_status = {"running": False, "log": [], "done": False, "error": None}


def run_engine():
    engine_status["running"] = True
    engine_status["done"]    = False
    engine_status["error"]   = None
    engine_status["log"]     = []

    import pandas as pd
    import numpy as np

    try:
        engine_status["log"].append("Loading data...")
        df = pd.read_csv(r"C:\Users\razor\OneDrive\Desktop\Loan_Default.csv")

        target_col = "Status"
        num_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
        if target_col in num_cols: num_cols.remove(target_col)
        if target_col in cat_cols: cat_cols.remove(target_col)

        from sklearn.impute import SimpleImputer
        df[["loan_limit","approv_in_adv","loan_purpose","Neg_ammortization",
            "age","submission_of_application"]] = \
            SimpleImputer(strategy="most_frequent").fit_transform(
            df[["loan_limit","approv_in_adv","loan_purpose","Neg_ammortization",
                "age","submission_of_application"]])
        df[["rate_of_interest","Interest_rate_spread","Upfront_charges","term",
            "property_value","income","LTV","dtir1"]] = \
            SimpleImputer(strategy="mean").fit_transform(
            df[["rate_of_interest","Interest_rate_spread","Upfront_charges","term",
                "property_value","income","LTV","dtir1"]])

        engine_status["log"].append("Imputation complete. Splitting data...")

        from sklearn.model_selection import train_test_split
        X = df.drop("Status", axis=1)
        y = df["Status"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        sensitive_train = X_train["Gender"]
        sensitive_test  = X_test["Gender"]

        engine_status["log"].append("Training base model...")

        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression

        preprocessor = ColumnTransformer([
            ("num", MinMaxScaler(), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1), cat_cols)
        ])
        loan_model = Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ])
        loan_model.fit(X_train, y_train)

        engine_status["log"].append("Applying ThresholdOptimizer for fairness...")

        from fairlearn.postprocessing import ThresholdOptimizer
        optimizer = ThresholdOptimizer(
            estimator=loan_model, constraints="equalized_odds",
            objective="balanced_accuracy_score",
            predict_method="predict_proba", prefit=True)
        optimizer.fit(X_train, y_train, sensitive_features=sensitive_train)

        from sklearn.metrics import accuracy_score
        pred_base = loan_model.predict(X_test)
        pred_fair = optimizer.predict(X_test, sensitive_features=sensitive_test)

        engine_status["log"].append("Computing fairness metrics...")

        from fairlearn.metrics import (MetricFrame, selection_rate,
            equalized_odds_difference, false_positive_rate, false_negative_rate)

        def get_fairness(y_true, y_pred, sensitive):
            eq = equalized_odds_difference(y_true=y_true, y_pred=y_pred,
                                           sensitive_features=sensitive)
            mf_sel = MetricFrame(metrics=selection_rate, y_true=y_true,
                                 y_pred=y_pred, sensitive_features=sensitive)
            mf_eq  = MetricFrame(metrics={"FPR": false_positive_rate,
                                          "FNR": false_negative_rate},
                                 y_true=y_true, y_pred=y_pred,
                                 sensitive_features=sensitive)
            return {
                "equalized_odds_difference": round(float(eq), 4),
                "fca_pass": bool(eq < 0.1),
                "selection_rate_by_group": mf_sel.by_group.to_dict(),
                "fpr_fnr_by_group": {
                    col: mf_eq.by_group[col].to_dict()
                    for col in mf_eq.by_group.columns
                },
            }

        fairness_base = get_fairness(y_test, pred_base, sensitive_test)
        fairness_fair = get_fairness(y_test, pred_fair, sensitive_test)

        engine_status["log"].append("Computing SHAP values...")

        import shap
        X_sample      = X_test.sample(1000, random_state=42)
        X_transformed = loan_model.named_steps["prep"].transform(X_sample)
        num_fn = num_cols
        cat_fn = loan_model.named_steps["prep"].named_transformers_["cat"]\
                     .get_feature_names_out(cat_cols).tolist()
        all_fn = num_fn + cat_fn

        explainer   = shap.Explainer(loan_model.named_steps["clf"], X_transformed)
        shap_values = explainer(X_transformed)
        importance  = np.abs(shap_values.values).mean(axis=0)

        shap_df = pd.DataFrame({"feature": all_fn, "importance": importance})\
                    .sort_values("importance", ascending=False).reset_index(drop=True)
        top_features = shap_df.head(10).to_dict("records")

        engine_status["log"].append("Generating FCA report via Mistral...")

        import requests as req
        fca_pass = fairness_fair["fca_pass"]
        prompt = f"""You are a senior FCA regulatory compliance analyst at a UK bank.
Write a formal model governance report.

BEFORE MITIGATION: Equalized Odds Difference: {fairness_base['equalized_odds_difference']} — FAIL
AFTER MITIGATION:  Equalized Odds Difference: {fairness_fair['equalized_odds_difference']} — {'PASS' if fca_pass else 'FAIL'}
Selection Rate by Gender: {json.dumps(fairness_fair['selection_rate_by_group'])}
Top 5 SHAP drivers: {json.dumps(top_features[:5])}

Write 3 sections under 250 words:
1. Fairness Assessment
2. Key Risk Drivers
3. Recommended Actions"""

        try:
            r = req.post("http://localhost:11434/api/generate",
                         json={"model": "mistral", "prompt": prompt, "stream": False},
                         timeout=180)
            report_text = r.json()["response"].strip()
        except Exception as e:
            report_text = f"Ollama unavailable: {e}"

        audit_record = {
            "metadata": {
                "model_type": "LogisticRegression + ThresholdOptimizer",
                "dataset_rows": int(df.shape[0]),
                "test_size": len(X_test),
                "generated_by": "Regulatory Fairness Engine v2.0",
            },
            "performance": {
                "base_accuracy": round(float(accuracy_score(y_test, pred_base)), 4),
                "fair_accuracy": round(float(accuracy_score(y_test, pred_fair)), 4),
            },
            "fairness_before": fairness_base,
            "fairness_after":  fairness_fair,
            "shap_top_features": top_features,
            "fca_report": report_text,
            "fca_threshold_equalized_odds": 0.1,
            "fca_pass": fca_pass,
        }

        with open(AUDIT_PATH, "w") as f:
            json.dump(audit_record, f, indent=2)

        engine_status["log"].append("✅ Complete — audit_mart.json saved.")
        engine_status["done"] = True

    except Exception as e:
        engine_status["error"] = str(e)
        engine_status["log"].append(f"❌ Error: {e}")
    finally:
        engine_status["running"] = False


@app.get("/audit")
def get_audit():
    if not AUDIT_PATH.exists():
        return JSONResponse({"error": "No audit file found. Run the engine first."}, 404)
    with open(AUDIT_PATH) as f:
        return json.load(f)


@app.post("/run")
def trigger_engine():
    if engine_status["running"]:
        return {"message": "Engine already running"}
    thread = threading.Thread(target=run_engine, daemon=True)
    thread.start()
    return {"message": "Engine started"}


@app.get("/status")
def get_status():
    return engine_status
