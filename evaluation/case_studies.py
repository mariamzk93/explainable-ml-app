"""Three case studies and a LIME seed-stability check.

Run from the project folder, after evaluate_explanations.py:
    python evaluation/case_studies.py

Case 1: correctly flagged as higher risk (p >= threshold and TARGET = 1)
Case 2: correctly not flagged, clear low risk (p < threshold and TARGET = 0, lowest p)
Case 3: the customer where SHAP and LIME agree least (lowest top-3 agreement, then lowest LIME R2)

Uses only the saved artifacts. The model is never retrained.
"""
import json
import sys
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

import credit_preprocessing  # noqa: E402,F401
from shap_utils import explain_customer  # noqa: E402
from lime_utils import explain_lime_customer  # noqa: E402

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=FutureWarning)

ARTIFACTS = ROOT / "artifacts"
OUT = ROOT / "evaluation"
SEEDS = list(range(10))


def pick_cases(results):
    flagged_right = results[(results["Predicted_Class"] == 1) & (results["True_TARGET"] == 1)]
    if flagged_right.empty:  # fall back to the highest-risk customer
        flagged_right = results.sort_values("Model_Probability", ascending=False)
    case1 = flagged_right.sort_values("Model_Probability", ascending=False).iloc[0]

    low_right = results[(results["Predicted_Class"] == 0) & (results["True_TARGET"] == 0)]
    case2 = low_right.sort_values("Model_Probability").iloc[0]

    rest = results[~results["Customer_Index"].isin([case1["Customer_Index"], case2["Customer_Index"]])]
    case3 = rest.sort_values(["Top3_Agreement", "LIME_Local_Fidelity_R2"]).iloc[0]

    return [
        ("Case 1", "Correctly flagged as higher risk", case1),
        ("Case 2", "Correctly not flagged (clear low risk)", case2),
        ("Case 3", "SHAP and LIME agree least", case3),
    ]


def lime_bar(table, title, path):
    top = table.head(10).iloc[::-1]
    colors = ["#ff0051" if w > 0 else "#008bfb" for w in top["LIME_Weight"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(top["Feature"], top["LIME_Weight"], color=colors)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("LIME weight (probability scale)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    import shap

    model = joblib.load(ARTIFACTS / "final_model.joblib")
    threshold = float(joblib.load(ARTIFACTS / "decision_threshold.joblib")["threshold"])
    shap_explainer = joblib.load(ARTIFACTS / "shap_explainer.joblib")
    shap_mapping = joblib.load(ARTIFACTS / "shap_feature_mapping.joblib")
    lime_sample = joblib.load(ARTIFACTS / "lime_training_sample.joblib")
    lime_meta = joblib.load(ARTIFACTS / "lime_feature_metadata.joblib")
    with open(ARTIFACTS / "feature_metadata.json", "r", encoding="utf-8") as f:
        feature_order = json.load(f)["feature_order"]

    results = pd.read_csv(OUT / "explanation_evaluation_30.csv")
    sample = pd.read_csv(OUT / "sampled_customers_30.csv", index_col=0)

    case_rows, detail_rows, stability_rows, stability_summary = [], [], [], []

    for label, description, info in pick_cases(results):
        cid = int(info["Customer_Index"])
        customer = sample.loc[[cid], feature_order].copy()
        tag = label.lower().replace(" ", "")

        shap_result = explain_customer(customer, model, shap_explainer, shap_mapping)
        lime_result = explain_lime_customer(customer, model, lime_sample, lime_meta, random_state=42)

        # ---- charts ----
        shap.plots.waterfall(shap_result["shap_explanation"], max_display=10, show=False)
        plt.title(f"{label}: SHAP explanation (customer {cid})")
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_shap_waterfall.png", dpi=150, bbox_inches="tight")
        plt.close("all")
        lime_bar(lime_result["explanation_table"], f"{label}: LIME explanation (customer {cid})",
                 OUT / f"{tag}_lime_bar.png")

        # ---- case summary ----
        case_rows.append({
            "Case": label, "Description": description, "Customer_Index": cid,
            "True_TARGET": int(info["True_TARGET"]),
            "Model_Probability": shap_result["probability"],
            "Flagged": int(shap_result["probability"] >= threshold),
            "SHAP_Baseline": shap_result["baseline"],
            "LIME_Local_Fidelity_R2": lime_result["local_fidelity_r2"],
            "LIME_Surrogate_Prediction": lime_result["surrogate_prediction"],
            "SHAP_Top3": info["SHAP_Top3"], "LIME_Top3": info["LIME_Top3"],
            "Top3_Agreement": info["Top3_Agreement"],
            "Directional_Agreement": info["Directional_Agreement"],
        })

        shap_t = shap_result["explanation_table"][["Feature", "Customer_Value", "SHAP_Value"]]
        lime_t = lime_result["explanation_table"][["Feature", "Condition", "LIME_Weight"]]
        merged = shap_t.merge(lime_t, on="Feature").head(8)
        merged.insert(0, "Case", label)
        detail_rows.append(merged)

        # ---- LIME seed stability (10 runs) ----
        weights, r2s, top3s = [], [], []
        for seed in SEEDS:
            run = explain_lime_customer(customer, model, lime_sample, lime_meta, random_state=seed)
            table = run["explanation_table"].set_index("Feature")["LIME_Weight"]
            weights.append(table.rename(seed))
            r2s.append(run["local_fidelity_r2"])
            top3s.append(tuple(sorted(table.abs().sort_values(ascending=False).head(3).index)))
        w = pd.concat(weights, axis=1)
        stats = pd.DataFrame({
            "Case": label,
            "Feature": w.index,
            "Mean_Weight": w.mean(axis=1).values,
            "Std_Weight": w.std(axis=1).values,
        })
        stats["Coefficient_of_Variation"] = stats["Std_Weight"] / stats["Mean_Weight"].abs().replace(0, np.nan)
        stats["Abs_Mean"] = stats["Mean_Weight"].abs()
        stats = stats.sort_values("Abs_Mean", ascending=False).drop(columns="Abs_Mean")
        stability_rows.append(stats)

        most_common = max(set(top3s), key=top3s.count)
        top_features = stats.head(5)
        stability_summary.append({
            "Case": label, "Customer_Index": cid, "Runs": len(SEEDS),
            "LIME_R2_Mean": float(np.mean(r2s)), "LIME_R2_Std": float(np.std(r2s, ddof=1)),
            "LIME_R2_Min": float(np.min(r2s)), "LIME_R2_Max": float(np.max(r2s)),
            "Most_Common_Top3": ", ".join(most_common),
            "Runs_With_That_Top3": top3s.count(most_common),
            "Median_CV_Top5_Features": float(top_features["Coefficient_of_Variation"].median()),
        })
        print(f"{label} (customer {cid}): p={shap_result['probability']:.3f}, TARGET={int(info['True_TARGET'])}, "
              f"LIME R2={lime_result['local_fidelity_r2']:.3f}, same top-3 in "
              f"{top3s.count(most_common)}/{len(SEEDS)} LIME runs")

    pd.DataFrame(case_rows).to_csv(OUT / "case_studies_summary.csv", index=False)
    pd.concat(detail_rows).to_csv(OUT / "case_studies_top_features.csv", index=False)
    pd.concat(stability_rows).to_csv(OUT / "lime_seed_stability_cases.csv", index=False)
    summary = pd.DataFrame(stability_summary)
    summary.to_csv(OUT / "lime_seed_stability_summary.csv", index=False)

    # ---- stability chart: mean +/- std of the top 5 LIME weights per case ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, stats in zip(axes, stability_rows):
        top = stats.head(5).iloc[::-1]
        ax.barh(top["Feature"], top["Mean_Weight"], xerr=top["Std_Weight"],
                color=["#ff0051" if v > 0 else "#008bfb" for v in top["Mean_Weight"]], capsize=4)
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_title(f"{stats['Case'].iloc[0]}: LIME weight over 10 seeds")
        ax.set_xlabel("Mean weight (bar) and std (line)")
    fig.tight_layout()
    fig.savefig(OUT / "lime_seed_stability_cases.png", dpi=150)
    plt.close(fig)

    print("\nCASES")
    print(pd.DataFrame(case_rows)[["Case", "Customer_Index", "True_TARGET", "Model_Probability", "Flagged",
                                   "LIME_Local_Fidelity_R2", "Top3_Agreement"]].round(4).to_string(index=False))
    print("\nTOP FEATURES (SHAP value and LIME weight)")
    print(pd.concat(detail_rows).round(4).to_string(index=False))
    print("\nLIME SEED STABILITY (10 runs per case)")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
