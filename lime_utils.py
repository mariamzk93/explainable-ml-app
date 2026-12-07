
import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer
from credit_preprocessing import clean_credit_data


def explain_lime_customer(
    customer_df,
    model,
    training_sample,
    metadata,
    random_state=42,
    num_samples=5000
):

    features = metadata["original_features"]
    feature_info = metadata["feature_metadata"]
    category_names = metadata["category_names"]

    if len(customer_df) != 1:
        raise ValueError("Exactly one customer is required.")

    customer_df = customer_df[features].copy()

    customer_df = clean_credit_data(
        customer_df
    ).replace({None: np.nan})

    original_values = customer_df.iloc[0].to_dict()

    encoded_customer = []

    # ==================================================
    # ENCODE CUSTOMER FEATURES
    # ==================================================

    for feature in features:

        info = feature_info[feature]
        value = original_values[feature]

        if pd.isna(value):

            code = 0

        elif info["type"] == "numeric":

            value = float(value)

            if not np.isfinite(value):
                raise ValueError(
                    f"Invalid numerical value: {feature}"
                )

            code = int(
                np.searchsorted(
                    info["cuts"],
                    value,
                    side="right"
                ) + 1
            )

        else:

            value = str(value)

            if value not in info["mapping"]:
                raise ValueError(
                    f"Unknown category: {feature} = {value}"
                )

            code = info["mapping"][value]

        encoded_customer.append(code)

    encoded_customer = np.asarray(
        encoded_customer,
        dtype=float
    )

    # ==================================================
    # PREDICTION WRAPPER
    # ==================================================

    def predict_from_encoded(encoded_rows):

        encoded_rows = np.asarray(encoded_rows)

        decoded_data = {}

        for index, feature in enumerate(features):

            info = feature_info[feature]

            decoded_values = []

            for code in encoded_rows[:, index]:

                code = int(code)

                if code == int(encoded_customer[index]):

                    value = original_values[feature]

                elif code == 0:

                    value = np.nan

                elif info["type"] == "numeric":

                    value = info["representatives"][code]

                else:

                    value = info["categories"][code - 1]

                decoded_values.append(value)

            decoded_data[feature] = decoded_values

        decoded_df = pd.DataFrame(
            decoded_data,
            columns=features
        )

        for feature in features:

            if feature_info[feature]["type"] == "numeric":

                decoded_df[feature] = pd.to_numeric(
                    decoded_df[feature],
                    errors="raise"
                ).astype(float)

            else:

                decoded_df[feature] = (
                    decoded_df[feature].astype(object)
                )

        decoded_df = decoded_df.replace(
            {None: np.nan}
        )

        return model.predict_proba(decoded_df)

    # ==================================================
    # VERIFY MODEL PROBABILITY
    # ==================================================

    model_probability = float(
        model.predict_proba(customer_df)[0, 1]
    )

    wrapper_probability = float(
        predict_from_encoded(
            encoded_customer.reshape(1, -1)
        )[0, 1]
    )

    assert np.isclose(
        model_probability,
        wrapper_probability,
        atol=1e-8,
        rtol=0
    ), "Prediction wrapper verification failed."

    # ==================================================
    # CREATE LIME EXPLAINER
    # ==================================================

    explainer = LimeTabularExplainer(

        training_data=training_sample,

        feature_names=features,

        class_names=[
            "No repayment difficulty",
            "Repayment difficulty"
        ],

        categorical_features=list(
            range(len(features))
        ),

        categorical_names=category_names,

        discretize_continuous=False,

        feature_selection="none",

        mode="classification",

        random_state=random_state

    )

    # ==================================================
    # GENERATE LIME EXPLANATION
    # ==================================================

    explanation = explainer.explain_instance(

        data_row=encoded_customer,

        predict_fn=predict_from_encoded,

        labels=(1,),

        num_features=len(features),

        num_samples=num_samples

    )

    # ==================================================
    # CALCULATE LOCAL FIDELITY
    # ==================================================

    local_fidelity = float(
        explanation.score
    )

    surrogate_prediction = float(
        np.asarray(
            explanation.local_pred
        ).reshape(-1)[0]
    )

    intercept = float(
        explanation.intercept[1]
    )

    absolute_error = abs(
        model_probability - surrogate_prediction
    )

    weights = dict(
        explanation.local_exp[1]
    )

    contributions = np.array([
        weights.get(i, 0.0)
        for i in range(len(features))
    ])

    reconstructed_surrogate = float(
        intercept + contributions.sum()
    )

    assert np.isclose(
        surrogate_prediction,
        reconstructed_surrogate,
        atol=1e-8,
        rtol=0
    ), "Surrogate reconstruction failed."

    assert np.isclose(
        explanation.predict_proba[1],
        model_probability,
        atol=1e-8,
        rtol=0
    ), "LIME model probability mismatch."

    # ==================================================
    # CREATE EXPLANATION TABLE
    # ==================================================

    explanation_table = pd.DataFrame({

        "Feature": features,

        "Customer_Value": [
            original_values[f]
            for f in features
        ],

        "Condition": [
            category_names[i][int(encoded_customer[i])]
            for i in range(len(features))
        ],

        "LIME_Weight": contributions

    })

    explanation_table["Absolute_Importance"] = (
        explanation_table["LIME_Weight"].abs()
    )

    explanation_table["Impact"] = np.select(

        [
            contributions > 0,
            contributions < 0
        ],

        [
            "Increases local predicted risk",
            "Decreases local predicted risk"
        ],

        default="No contribution"

    )

    explanation_table = explanation_table.sort_values(

        "Absolute_Importance",

        ascending=False

    ).reset_index(drop=True)

    # ==================================================
    # RETURN RESULTS
    # ==================================================

    return {

        "probability": model_probability,

        "wrapper_probability": wrapper_probability,

        "intercept": intercept,

        "local_fidelity_r2": local_fidelity,

        "surrogate_prediction": surrogate_prediction,

        "reconstructed_surrogate": reconstructed_surrogate,

        "absolute_error": absolute_error,

        "explanation_table": explanation_table,

        "lime_explanation": explanation,

        "random_state": random_state,

        "num_samples": num_samples

    }
