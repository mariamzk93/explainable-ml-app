"""Evaluate the SHAP and LIME explanations on 30 random test customers.

Run from the project folder:
    python evaluation/evaluate_explanations.py

Uses only the saved artifacts. The model is never retrained.
Outputs (in the evaluation folder):
    explanation_evaluation_30.csv   one row per customer
    explanation_summary.csv         mean / median / min / max of each measure
    lime_r2_histogram.png           LIME local fidelity across the 30 customers
    top3_agreement_bar.png          how often SHAP and LIME share their top-3 features
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import credit_preprocessing  # noqa: E402,F401  (the saved model needs this module)
from shap_utils import explain_customer  # noqa: E402
from lime_utils import explain_lime_customer  # noqa: E402

warnings.filterwarnings("ignore", message="X does not have valid feature names")

ARTIFACTS = ROOT / "artifacts"
OUT = ROOT / "evaluation"
OUT.mkdir(exist_ok=True)

N_CUSTOMERS = 30
SAMPLE_SEED = 42
LIME_SEED = 42
LOW_FIDELITY = 0.3


def compare_explanations(shap_table, lime_table):
    """Top-3 overlap and directional agreement (same definition as the app and the notebook)."""
    comp = shap_table[["Feature", "SHAP_Value"]].merge(
        lime_table[["Feature", "LIME_Weight"]], on="Feature", how="inner", validate="one_to_one")
    comp["SHAP_Absolute"] = comp["SHAP_Value"].abs()
    comp["LIME_Absolute"] = comp["LIME_Weight"].abs()
    shap_top3 = comp.sort_values(["SHAP_Absolute", "Feature"], ascending=[False, True]).head(3)
    lime_top3 = comp.sort_values(["LIME_Absolute", "Feature"], ascending=[False, True]).head(3)
    shared = set(shap_top3["Feature"]) & set(lime_top3["Feature"])
    both = comp[comp["Feature"].isin(shared)]
    comparable = both[(both["SHAP_Value"].abs() > 1e-12) & (both["LIME_Weight"].abs() > 1e-12)]
    if len(comparable):
        directional = float((np.sign(comparable["SHAP_Value"]) == np.sign(comparable["LIME_Weight"])).mean())
    else:
        directional = np.nan
    return list(shap_top3["Feature"]), list(lime_top3["Feature"]), sorted(shared), len(shared) / 3, directional


def main():
    # ---- load saved files ----
    model = joblib.load(ARTIFACTS / "final_model.joblib")
    threshold = float(joblib.load(ARTIFACTS / "decision_threshold.joblib")["threshold"])
    shap_explainer = joblib.load(ARTIFACTS / "shap_explainer.joblib")
    shap_mapping = joblib.load(ARTIFACTS / "shap_feature_mapping.joblib")
    lime_sample = joblib.load(ARTIFACTS / "lime_training_sample.joblib")
    lime_meta = joblib.load(ARTIFACTS / "lime_feature_metadata.joblib")
    with open(ARTIFACTS / "feature_metadata.json", "r", encoding="utf-8") as f:
        feature_order = json.load(f)["feature_order"]

    test = pd.read_csv(ROOT / "data" / "test_set_compact.csv", index_col=0)
    print(f"Test set: {test.shape[0]:,} customers. Decision threshold: {threshold}")

    sample = test.sample(n=N_CUSTOMERS, random_state=SAMPLE_SEED)
    sample.to_csv(OUT / "sampled_customers_30.csv")

    rows = []
    start = time.time()
    for number, (customer_id, row) in enumerate(sample.iterrows(), start=1):
        customer = sample.loc[[customer_id], feature_order].copy()

        shap_result = explain_customer(customer, model, shap_explainer, shap_mapping)
        lime_result = explain_lime_customer(customer, model, lime_sample, lime_meta, random_state=LIME_SEED)

        if shap_result["absolute_error"] >= 1e-5:
            raise ValueError(f"SHAP check failed for customer {customer_id}")

        shap_top3, lime_top3, shared, overlap, directional = compare_explanations(
            shap_result["explanation_table"], lime_result["explanation_table"])

        probability = shap_result["probability"]
        rows.append({
            "Customer_Index": customer_id,
            "True_TARGET": int(row["TARGET"]),
            "Model_Probability": probability,
            "Predicted_Class": int(probability >= threshold),
            "SHAP_Baseline": shap_result["baseline"],
            "SHAP_Absolute_Error": shap_result["absolute_error"],
            "LIME_Local_Fidelity_R2": lime_result["local_fidelity_r2"],
            "LIME_Surrogate_Prediction": lime_result["surrogate_prediction"],
            "Model_vs_Surrogate_Gap": abs(probability - lime_result["surrogate_prediction"]),
            "SHAP_Top3": ", ".join(shap_top3),
            "LIME_Top3": ", ".join(lime_top3),
            "Shared_Top3": ", ".join(shared),
            "Top3_Agreement": overlap,
            "Directional_Agreement": directional,
        })
        elapsed = time.time() - start
        print(f"[{number:2d}/{N_CUSTOMERS}] customer {customer_id}: p={probability:.3f}, "
              f"LIME R2={lime_result['local_fidelity_r2']:.3f}, top-3 agreement={overlap:.2f} "
              f"({elapsed:.0f}s so far)")

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "explanation_evaluation_30.csv", index=False)

    # ---- summary ----
    measures = ["SHAP_Absolute_Error", "LIME_Local_Fidelity_R2", "Model_vs_Surrogate_Gap",
                "Top3_Agreement", "Directional_Agreement"]
    summary = results[measures].agg(["mean", "median", "min", "max", "std"]).T
    summary["count"] = results[measures].notna().sum()
    summary.index.name = "Measure"
    summary.to_csv(OUT / "explanation_summary.csv")

    extra = pd.DataFrame([
        ("Customers evaluated", len(results)),
        ("Customers with LIME R2 below 0.3", int((results["LIME_Local_Fidelity_R2"] < LOW_FIDELITY).sum())),
        ("Share with LIME R2 below 0.3", round(float((results["LIME_Local_Fidelity_R2"] < LOW_FIDELITY).mean()), 3)),
        ("Customers with no shared top-3 feature", int((results["Top3_Agreement"] == 0).sum())),
        ("Customers flagged as higher risk (p >= threshold)", int(results["Predicted_Class"].sum())),
        ("Customers with TARGET = 1", int(results["True_TARGET"].sum())),
        ("Correctly flagged (p >= threshold and TARGET = 1)",
         int(((results["Predicted_Class"] == 1) & (results["True_TARGET"] == 1)).sum())),
        ("Correctly not flagged (p < threshold and TARGET = 0)",
         int(((results["Predicted_Class"] == 0) & (results["True_TARGET"] == 0)).sum())),
    ], columns=["Item", "Value"], dtype=object)
    extra.to_csv(OUT / "explanation_counts.csv", index=False)

    # ---- charts ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(results["LIME_Local_Fidelity_R2"], bins=10, color="#4c78a8", edgecolor="white")
    ax.axvline(LOW_FIDELITY, color="#d62728", linestyle="--", label="R² = 0.3")
    ax.set_xlabel("LIME local fidelity (R²)")
    ax.set_ylabel("Number of customers")
    ax.set_title(f"LIME local fidelity across {len(results)} test customers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "lime_r2_histogram.png", dpi=150)
    plt.close(fig)

    levels = [0, 1 / 3, 2 / 3, 1]
    counts = [int(np.isclose(results["Top3_Agreement"], v).sum()) for v in levels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["0 of 3", "1 of 3", "2 of 3", "3 of 3"], counts, color="#4c78a8")
    for i, c in enumerate(counts):
        ax.text(i, c, str(c), ha="center", va="bottom")
    ax.set_xlabel("Top-3 features shared by SHAP and LIME")
    ax.set_ylabel("Number of customers")
    ax.set_title("SHAP vs LIME top-3 agreement")
    fig.tight_layout()
    fig.savefig(OUT / "top3_agreement_bar.png", dpi=150)
    plt.close(fig)

    print("\nSUMMARY")
    print(summary.round(4).to_string())
    print()
    print(extra.to_string(index=False))
    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
