
import numpy as np
import pandas as pd
import shap


def explain_customer(customer_df, model, explainer, mapping):

    features = mapping["original_features"]

    # Maintain original feature ordering
    customer_df = customer_df[features].copy()

    if len(customer_df) != 1:
        raise ValueError("Exactly one customer is required.")

    # Apply the saved preprocessing pipeline
    preprocessor = model.named_steps["preprocessing"]

    transformed = preprocessor.transform(customer_df)

    # Calculate SHAP contributions
    values = explainer.shap_values(transformed)

    if isinstance(values, list):
        values = values[1]

    values = np.asarray(values)

    if values.ndim == 3:
        values = values[:, :, 1]

    if values.shape != transformed.shape:
        raise ValueError("SHAP feature dimensions do not match.")

    # Extract positive-class baseline
    expected = np.asarray(
        explainer.expected_value
    ).reshape(-1)

    baseline = float(
        expected[1] if len(expected) == 2 else expected[0]
    )

    # Aggregate 138 transformed features into 30
    grouped = dict.fromkeys(features, 0.0)

    for index, feature in mapping["feature_mapping"].items():

        grouped[feature] += float(values[0, int(index)])

    contributions = np.array([
        grouped[f] for f in features
    ])

    # Predict positive-class probability
    probability = float(
        model.predict_proba(customer_df)[0, 1]
    )

    # SHAP reconstruction
    reconstructed = float(
        baseline + contributions.sum()
    )

    error = abs(probability - reconstructed)

    if error >= 1e-5:
        raise ValueError("SHAP reconstruction check failed.")

    # Create human-readable explanation
    explanation_table = pd.DataFrame({
        "Feature": features,
        "Customer_Value": customer_df.iloc[0].values,
        "SHAP_Value": contributions
    })

    explanation_table["Absolute_Importance"] = (
        explanation_table["SHAP_Value"].abs()
    )

    explanation_table["Impact"] = np.select(
        [
            contributions > 0,
            contributions < 0
        ],
        [
            "Increases predicted risk",
            "Decreases predicted risk"
        ],
        default="No contribution"
    )

    explanation_table = explanation_table.sort_values(
        "Absolute_Importance",
        ascending=False
    )

    # Create SHAP waterfall object
    explanation = shap.Explanation(
        values=contributions,
        base_values=baseline,
        feature_names=features
    )

    return {
        "probability": probability,
        "baseline": baseline,
        "reconstructed_probability": reconstructed,
        "absolute_error": error,
        "explanation_table": explanation_table,
        "shap_explanation": explanation
    }
