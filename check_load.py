import json, joblib, numpy as np, pandas as pd
from shap_utils import explain_customer
from lime_utils import explain_lime_customer

model = joblib.load("artifacts/final_model.joblib")
shap_explainer = joblib.load("artifacts/shap_explainer.joblib")
shap_mapping = joblib.load("artifacts/shap_feature_mapping.joblib")
lime_sample = joblib.load("artifacts/lime_training_sample.joblib")
lime_meta = joblib.load("artifacts/lime_feature_metadata.joblib")
threshold = float(joblib.load("artifacts/decision_threshold.joblib")["threshold"])

with open("artifacts/demo_customer.json") as f:
    demo = json.load(f)
customer = pd.DataFrame([demo]).replace({None: np.nan})

s = explain_customer(customer, model, shap_explainer, shap_mapping)
l = explain_lime_customer(customer, model, lime_sample, lime_meta, random_state=42)

print("Threshold:", threshold)
print("Model probability:", round(s["probability"], 6))
print("Predicted class:", int(s["probability"] >= threshold))
print("SHAP baseline:", round(s["baseline"], 6))
print("SHAP reconstruction error:", s["absolute_error"])
print("LIME local fidelity R2:", round(l["local_fidelity_r2"], 4))
print("LIME surrogate prediction:", round(l["surrogate_prediction"], 6))
print("Model loads and both explainers run: PASS")
