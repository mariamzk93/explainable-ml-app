"""Explainable credit risk app (version 6: same features, faster start).

The app only LOADS the saved model and explainers. It never retrains.
"""
import json
import math
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# shap, lime and the helper modules are imported later, only when they are needed,
# so that the page appears immediately when the app starts.

ARTIFACTS = Path("artifacts")

st.set_page_config(page_title="Credit Risk Explainer", page_icon=None, layout="wide")

# ----------------------------------------------------------------------------
# Friendly names, help text and groups for the 30 features
# ----------------------------------------------------------------------------
INFO = {
    "AMT_INCOME_TOTAL": ("Annual income", "Total yearly income of the applicant."),
    "AMT_CREDIT": ("Loan amount", "Total amount of the loan."),
    "AMT_ANNUITY": ("Loan annuity", "Regular loan payment."),
    "AMT_GOODS_PRICE": ("Price of the goods", "Price of the goods the loan is for."),
    "EXT_SOURCE_1": ("External credit score 1", "Score from an external source, between 0 and 1. Higher is better."),
    "EXT_SOURCE_2": ("External credit score 2", "Score from an external source, between 0 and 1. Higher is better."),
    "EXT_SOURCE_3": ("External credit score 3", "Score from an external source, between 0 and 1. Higher is better."),
    "DAYS_EMPLOYED": ("Years in current job", "How long the applicant has been employed."),
    "NAME_INCOME_TYPE": ("Income type", "Main type of income."),
    "OCCUPATION_TYPE": ("Occupation", "Type of work."),
    "ORGANIZATION_TYPE": ("Employer type", "Type of organisation the applicant works for."),
    "DAYS_BIRTH": ("Age (years)", "Age of the applicant."),
    "CNT_CHILDREN": ("Number of children", "Number of children."),
    "CNT_FAM_MEMBERS": ("Family members", "Number of family members."),
    "NAME_EDUCATION_TYPE": ("Education", "Highest education level."),
    "FLAG_OWN_CAR": ("Owns a car", "Does the applicant own a car?"),
    "FLAG_OWN_REALTY": ("Owns a house or flat", "Does the applicant own a house or flat?"),
    "OWN_CAR_AGE": ("Age of the car (years)", "How old the applicant's car is."),
    "NAME_CONTRACT_TYPE": ("Loan type", "Cash loan or revolving loan."),
    "NAME_HOUSING_TYPE": ("Housing situation", "Where the applicant lives."),
    "AMT_REQ_CREDIT_BUREAU_YEAR": ("Credit enquiries, last year", "Number of credit bureau enquiries in the last year."),
    "AMT_REQ_CREDIT_BUREAU_MON": ("Credit enquiries, last month", "Number of credit bureau enquiries in the last month."),
    "AMT_REQ_CREDIT_BUREAU_QRT": ("Credit enquiries, last 3 months", "Number of credit bureau enquiries in the last 3 months."),
    "OBS_30_CNT_SOCIAL_CIRCLE": ("Social circle: people observed", "People in the applicant's social circle that were checked for 30-day overdue payments."),
    "DEF_30_CNT_SOCIAL_CIRCLE": ("Social circle: people overdue", "People in the applicant's social circle with payments 30 days overdue."),
    "REGION_RATING_CLIENT": ("Region rating", "Rating of the region where the applicant lives: 1 is best, 3 is worst."),
    "REGION_POPULATION_RELATIVE": ("Region population density", "Relative population of the region (a small number)."),
    "DAYS_REGISTRATION": ("Years since registration changed", "Years since the applicant last changed their registration."),
    "DAYS_ID_PUBLISH": ("Years since ID document changed", "Years since the applicant last changed their identity document."),
    "DAYS_LAST_PHONE_CHANGE": ("Years since last phone change", "Years since the applicant last changed their phone."),
}

GROUPS = {
    "Loan and finances": ["NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"],
    "External credit scores": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
    "Work": ["NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "DAYS_EMPLOYED"],
    "About the applicant": ["DAYS_BIRTH", "NAME_EDUCATION_TYPE", "CNT_CHILDREN", "CNT_FAM_MEMBERS"],
    "Assets and housing": ["FLAG_OWN_CAR", "OWN_CAR_AGE", "FLAG_OWN_REALTY", "NAME_HOUSING_TYPE"],
    "Credit history": ["AMT_REQ_CREDIT_BUREAU_YEAR", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_MON",
                       "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE"],
    "Region and dates": ["REGION_RATING_CLIENT", "REGION_POPULATION_RELATIVE", "DAYS_REGISTRATION",
                         "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"],
}

# These features are stored as negative "days before the application". The form asks for years.
YEARS_FEATURES = {"DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"}
YES_NO = {"Y": "Yes", "N": "No"}
# Show a "Not available" box for features that are often missing in the training data
MISSING_BOX_FROM_PERCENT = 1.0


# ----------------------------------------------------------------------------
# Load the saved files once (no training happens here)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_model_files():
    """Model, threshold and feature information (needed to draw the form and predict)."""
    import credit_preprocessing  # noqa: F401  (the saved model needs this module to be importable)
    model = joblib.load(ARTIFACTS / "final_model.joblib")
    threshold = float(joblib.load(ARTIFACTS / "decision_threshold.joblib")["threshold"])
    with open(ARTIFACTS / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {"model": model, "threshold": threshold, "metadata": metadata}


@st.cache_resource(show_spinner="Loading the SHAP and LIME explainers...")
def load_explainers():
    """SHAP and LIME files (loaded the first time Predict is pressed)."""
    import shap  # noqa: F401  (the saved SHAP explainer needs shap to be importable)
    return {
        "shap_explainer": joblib.load(ARTIFACTS / "shap_explainer.joblib"),
        "shap_mapping": joblib.load(ARTIFACTS / "shap_feature_mapping.joblib"),
        "lime_sample": joblib.load(ARTIFACTS / "lime_training_sample.joblib"),
        "lime_meta": joblib.load(ARTIFACTS / "lime_feature_metadata.joblib"),
    }


# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
def render_feature(name, spec, container):
    """Draw one input and return its value (None means 'not available')."""
    label, help_text = INFO[name]
    slot_input = container.container()
    slot_missing = container.container()

    unknown = False
    if spec["missing_percentage"] >= MISSING_BOX_FROM_PERCENT:
        unknown = slot_missing.checkbox(
            "Not available", key=f"na_{name}",
            help=f"Missing for about {spec['missing_percentage']:.0f}% of applicants in the training data.",
        )

    if spec["type"] == "categorical":
        cats = spec["allowed_categories"]
        index = cats.index(spec["mode"]) if spec["mode"] in cats else 0
        fmt = (lambda v: YES_NO.get(v, v)) if set(cats) <= set(YES_NO) else (lambda v: v)
        value = slot_input.selectbox(label, cats, index=index, format_func=fmt,
                                     key=f"in_{name}", disabled=unknown, help=help_text)
        return None if unknown else value

    lo, hi, med = spec["minimum"], spec["maximum"], spec["median"]

    if name in YEARS_FEATURES:
        y_lo = math.ceil(abs(hi) / 365.25 * 10) / 10
        y_hi = math.floor(abs(lo) / 365.25 * 10) / 10
        default = min(max(round(abs(med) / 365.25, 1), y_lo), y_hi)
        years = slot_input.number_input(
            label, min_value=float(y_lo), max_value=float(y_hi), value=float(default), step=0.1,
            format="%.1f", key=f"in_{name}", disabled=unknown,
            help=f"{help_text} Allowed range: {y_lo:.1f} to {y_hi:.1f} years.")
        days = -int(round(years * 365.25))
        days = int(min(max(days, lo), hi))
        return None if unknown else float(days)

    if spec["integer_only"]:
        value = slot_input.number_input(
            label, min_value=int(lo), max_value=int(hi), value=int(med), step=1,
            key=f"in_{name}", disabled=unknown,
            help=f"{help_text} Allowed range: {int(lo)} to {int(hi)}.")
        return None if unknown else float(value)

    if name.startswith("AMT_"):
        step, fmt = 1000.0, "%.0f"
    elif name.startswith("EXT_SOURCE"):
        step, fmt = 0.01, "%.3f"
    else:
        step, fmt = 0.001, "%.5f"
    value = slot_input.number_input(
        label, min_value=float(lo), max_value=float(hi), value=float(med), step=step,
        format=fmt, key=f"in_{name}", disabled=unknown,
        help=f"{help_text} Allowed range: {lo:,.5g} to {hi:,.5g}.")
    return None if unknown else float(value)


def validate_inputs(values, metadata):
    """Check every value against the ranges and categories seen in the training data."""
    problems = []
    for name, spec in metadata["features"].items():
        value = values.get(name)
        label = INFO[name][0]
        if value is None:
            if not spec["allow_missing"]:
                problems.append(f"{label} is required.")
            continue
        if spec["type"] == "numeric":
            if not np.isfinite(value):
                problems.append(f"{label} must be a valid number.")
            elif value < spec["minimum"] or value > spec["maximum"]:
                problems.append(f"{label} is outside the range seen in the training data.")
        elif value not in spec["allowed_categories"]:
            problems.append(f"{label} has an option that the model does not know.")
    return problems


def build_customer_frame(values, metadata):
    """One-row table with the 30 original features, in the order the model expects."""
    order = metadata["feature_order"]
    frame = pd.DataFrame([{name: values[name] for name in order}]).replace({None: np.nan})
    for name in order:
        if metadata["features"][name]["type"] == "numeric":
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
        else:
            frame[name] = frame[name].astype(object)
    return frame


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("Credit Risk Explainer")
st.write(
    "Enter the details of one loan applicant. The app predicts the chance that the applicant "
    "will have repayment difficulties. This is a student project, not a real lending decision tool."
)

try:
    artifacts = load_model_files()
except Exception as error:  # show the real problem on the page instead of a blank screen
    st.error("The model files could not be loaded.")
    st.exception(error)
    st.stop()
model, threshold, metadata = artifacts["model"], artifacts["threshold"], artifacts["metadata"]

with st.sidebar:
    st.header("About this model")
    st.write(f"Model: **{metadata['model_name']}**")
    st.write(f"Decision threshold: **{threshold:.2f}**")
    st.write("The model is loaded from saved files. It is never retrained in this app.")

values = {}
for group_name, feature_names in GROUPS.items():
    with st.expander(group_name, expanded=(group_name == "Loan and finances")):
        columns = st.columns(2)
        for i, name in enumerate(feature_names):
            values[name] = render_feature(name, metadata["features"][name], columns[i % 2])

if st.button("Predict", type="primary"):
    problems = validate_inputs(values, metadata)
    if problems:
        st.error("Please fix these inputs first:")
        for p in problems:
            st.write(f"- {p}")
    else:
        try:
            customer = build_customer_frame(values, metadata)
            probability = float(model.predict_proba(customer)[0, 1])
            explainers = load_explainers()
            from shap_utils import explain_customer
            from lime_utils import explain_lime_customer
            with st.spinner("Working out why the model gave this prediction..."):
                shap_result = explain_customer(customer, model, explainers["shap_explainer"],
                                               explainers["shap_mapping"])
            with st.spinner("Building the LIME explanation (about 10 to 30 seconds)..."):
                lime_result = explain_lime_customer(customer, model, explainers["lime_sample"],
                                                    explainers["lime_meta"], random_state=42)
            st.session_state["customer"] = customer
            st.session_state["probability"] = probability
            st.session_state["shap_result"] = shap_result
            st.session_state["lime_result"] = lime_result
        except Exception as error:
            st.error("Something went wrong while explaining this prediction.")
            st.exception(error)

if "probability" in st.session_state:
    probability = st.session_state["probability"]
    st.subheader("Prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Chance of repayment difficulty", f"{probability:.1%}")
    c2.metric("Chance of no difficulty", f"{1 - probability:.1%}")
    c3.metric("Decision threshold", f"{threshold:.2f}")
    st.progress(min(max(probability, 0.0), 1.0))
    if probability >= threshold:
        st.warning("The predicted chance is at or above the threshold, so this applicant is flagged as higher risk.")
    else:
        st.success("The predicted chance is below the threshold, so this applicant is not flagged as higher risk.")
    st.caption(
        "The threshold was chosen when the model was built, to balance missed cases and false alarms. "
        "About 8 in 100 applicants in the training data had repayment difficulties."
    )


# ----------------------------------------------------------------------------
# SHAP explanation
# ----------------------------------------------------------------------------
def nice_value(feature, value):
    """Show a value the way a person would read it (years instead of days, short numbers)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Not available"
    if feature in YEARS_FEATURES:
        return f"{abs(float(value)) / 365.25:.1f} years"
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = float(value)
        return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:.3f}"
    return str(value)


def show_shap_section(result):
    import shap
    st.subheader("Why did the model predict this? (SHAP)")
    st.write(
        "SHAP shows how much each feature pushed the predicted chance up or down. "
        "The chart starts from the **average prediction** and adds each feature's push "
        "until it reaches this applicant's prediction. All numbers are on the "
        "**probability scale** (0 to 1, where 0.10 means 10%)."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Average prediction (baseline)", f"{result['baseline']:.4f}")
    c2.metric("Baseline + all feature pushes", f"{result['reconstructed_probability']:.4f}")
    c3.metric("Model prediction", f"{result['probability']:.4f}")
    st.caption(
        f"Check: the two numbers match. Absolute error = {result['absolute_error']:.2e} "
        "(it must be below 0.00001)."
    )

    raw = result["shap_explanation"]
    friendly = shap.Explanation(
        values=raw.values, base_values=raw.base_values,
        feature_names=[INFO.get(f, (f, ""))[0] for f in raw.feature_names],
    )
    shap.plots.waterfall(friendly, max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("Red bars push the risk up. Blue bars push the risk down. "
               "The 10 most important features are shown; the rest are grouped together.")

    table = result["explanation_table"].head(10).copy()
    table["Customer_Value"] = [
        nice_value(f, v) for f, v in zip(table["Feature"], table["Customer_Value"])
    ]
    table["Feature"] = table["Feature"].map(lambda f: INFO.get(f, (f, ""))[0])
    table["SHAP_Value"] = table["SHAP_Value"].round(4)
    table = table.rename(columns={
        "Customer_Value": "Value entered",
        "SHAP_Value": "Push on probability",
        "Impact": "Effect",
    })[["Feature", "Value entered", "Push on probability", "Effect"]]
    st.dataframe(table, hide_index=True, width="stretch")


if "shap_result" in st.session_state:
    show_shap_section(st.session_state["shap_result"])


# ----------------------------------------------------------------------------
# LIME explanation
# ----------------------------------------------------------------------------
def nice_condition(feature, condition):
    """Show the LIME group (for example '[-15744, -12401)') in years for day-based features."""
    text = str(condition)
    open_low = re.fullmatch(r"\[-inf, (-?[\d.]+)\)", text)
    open_high = re.fullmatch(r"\[(-?[\d.]+), inf\)", text)
    if feature not in YEARS_FEATURES:
        if open_low:
            return f"below {open_low.group(1)}"
        if open_high:
            return f"{open_high.group(1)} or more"
    if feature in YEARS_FEATURES:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(numbers) == 2:
            a, b = sorted(abs(float(n)) / 365.25 for n in numbers)
            return f"{a:.1f} to {b:.1f} years"
    return text


def show_lime_section(result):
    st.subheader("A second opinion (LIME)")
    st.write(
        "LIME builds a small, simple model around this one applicant and reads off which "
        "features matter in that small neighbourhood. It is a **local approximation**, so "
        "it can differ from SHAP. Each bar is how much a feature moves the simple model's "
        "estimate, on the probability scale."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Real model prediction", f"{result['probability']:.4f}")
    c2.metric("LIME simple-model prediction", f"{result['surrogate_prediction']:.4f}")
    c3.metric("Local fidelity (R\u00b2)", f"{result['local_fidelity_r2']:.3f}")
    st.caption(
        f"The gap between the two predictions is {result['absolute_error']:.4f}. "
        "Local fidelity (R\u00b2) says how closely the simple model copies the real model near this "
        "applicant: 1 is a perfect copy, 0 is no better than a flat guess."
    )
    if result["local_fidelity_r2"] < 0.3:
        st.warning(
            "Local fidelity is low, so the LIME explanation is only a rough guide here. "
            "Trust SHAP more for this applicant, and read the LIME bars as hints, not facts."
        )

    table = result["explanation_table"].copy()
    top = table.head(10).iloc[::-1]
    names = [INFO.get(f, (f, ""))[0] for f in top["Feature"]]
    colors = ["#ff0051" if w > 0 else "#008bfb" for w in top["LIME_Weight"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, top["LIME_Weight"], color=colors)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Push on the simple model's estimate (probability scale)")
    ax.set_title("Top 10 LIME features")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.caption("Red bars push the risk up. Blue bars push the risk down.")

    show = table.head(10).copy()
    show["Value entered"] = [nice_value(f, v) for f, v in zip(show["Feature"], show["Customer_Value"])]
    show["Group used by LIME"] = [nice_condition(f, c) for f, c in zip(show["Feature"], show["Condition"])]
    show["Feature"] = show["Feature"].map(lambda f: INFO.get(f, (f, ""))[0])
    show["Push on estimate"] = show["LIME_Weight"].round(4)
    show["Effect"] = show["Impact"]
    st.dataframe(show[["Feature", "Value entered", "Group used by LIME", "Push on estimate", "Effect"]],
                 hide_index=True, width="stretch")
    st.caption("LIME groups numbers into ranges, so it explains the range a value falls in, not the exact value.")


if "lime_result" in st.session_state:
    show_lime_section(st.session_state["lime_result"])


# ----------------------------------------------------------------------------
# Agreement between SHAP and LIME
# ----------------------------------------------------------------------------
def compare_explanations(shap_result, lime_result):
    """Same definition as in the notebook: top-3 overlap and directional agreement."""
    shap_table = shap_result["explanation_table"][["Feature", "SHAP_Value"]]
    lime_table = lime_result["explanation_table"][["Feature", "LIME_Weight"]]
    comp = shap_table.merge(lime_table, on="Feature", how="inner", validate="one_to_one")
    comp["SHAP_Absolute"] = comp["SHAP_Value"].abs()
    comp["LIME_Absolute"] = comp["LIME_Weight"].abs()

    shap_top3 = comp.sort_values(["SHAP_Absolute", "Feature"], ascending=[False, True]).head(3)
    lime_top3 = comp.sort_values(["LIME_Absolute", "Feature"], ascending=[False, True]).head(3)
    shared = set(shap_top3["Feature"]) & set(lime_top3["Feature"])

    both = comp[comp["Feature"].isin(shared)]
    comparable = both[(both["SHAP_Value"].abs() > 1e-12) & (both["LIME_Weight"].abs() > 1e-12)].copy()
    comparable["Same direction"] = np.sign(comparable["SHAP_Value"]) == np.sign(comparable["LIME_Weight"])
    directional = float(comparable["Same direction"].mean()) if len(comparable) else None

    return {
        "shap_top3": list(shap_top3["Feature"]),
        "lime_top3": list(lime_top3["Feature"]),
        "shared": sorted(shared),
        "overlap": len(shared) / 3,
        "comparable": comparable,
        "directional": directional,
    }


def show_agreement_section(shap_result, lime_result):
    agreement = compare_explanations(shap_result, lime_result)
    label = lambda f: INFO.get(f, (f, ""))[0]

    st.subheader("Do SHAP and LIME agree?")
    st.write(
        "When two explanation methods point to the same features, we can trust the story more. "
        "When they disagree, the explanation should be read with care."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**SHAP top 3**")
        for i, f in enumerate(agreement["shap_top3"], 1):
            st.write(f"{i}. {label(f)}")
    with right:
        st.markdown("**LIME top 3**")
        for i, f in enumerate(agreement["lime_top3"], 1):
            st.write(f"{i}. {label(f)}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Top-3 agreement", f"{agreement['overlap']:.0%}",
              help="Number of features that are in both top-3 lists, divided by 3.")
    shared_text = ", ".join(label(f) for f in agreement["shared"]) or "None"
    c2.metric("Shared top-3 features", f"{len(agreement['shared'])} of 3")
    if agreement["directional"] is None:
        c3.metric("Direction agreement", "Not applicable",
                  help="There are no shared top-3 features to compare.")
    else:
        c3.metric("Direction agreement", f"{agreement['directional']:.0%}",
                  help="Among the shared top-3 features, how often both methods say 'up' or both say 'down'.")
    st.caption(f"Shared features: {shared_text}.")

    if len(agreement["comparable"]):
        detail = agreement["comparable"].copy()
        detail["Feature"] = detail["Feature"].map(label)
        detail["SHAP"] = detail["SHAP_Value"].apply(lambda v: "pushes risk up" if v > 0 else "pushes risk down")
        detail["LIME"] = detail["LIME_Weight"].apply(lambda v: "pushes risk up" if v > 0 else "pushes risk down")
        detail["Same direction"] = detail["Same direction"].map({True: "Yes", False: "No"})
        st.dataframe(detail[["Feature", "SHAP", "LIME", "Same direction"]], hide_index=True, width="stretch")

    if agreement["overlap"] >= 2 / 3:
        st.success("The two methods mostly agree on the most important features for this applicant.")
    elif agreement["overlap"] > 0:
        st.info("The two methods agree on some, but not most, of the top features for this applicant.")
    else:
        st.warning("The two methods name different top features for this applicant.")
    if lime_result["local_fidelity_r2"] < 0.3:
        st.caption(
            "LIME's local fidelity is low for this applicant, so disagreement may come from LIME's "
            "rough approximation rather than from the model itself. SHAP is the more reliable of the two here."
        )


if "shap_result" in st.session_state and "lime_result" in st.session_state:
    show_agreement_section(st.session_state["shap_result"], st.session_state["lime_result"])


# ----------------------------------------------------------------------------
# Plain-language summary and limitations
# ----------------------------------------------------------------------------
def describe(feature, value):
    """'Price of the goods (450,000)' for use inside a sentence."""
    return f"{INFO.get(feature, (feature, ''))[0]} ({nice_value(feature, value)})"


def join_list(items):
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def show_summary_section(probability, threshold, shap_result, lime_result):
    st.subheader("In plain words")

    table = shap_result["explanation_table"]
    up = table[table["SHAP_Value"] > 0].head(2)
    down = table[table["SHAP_Value"] < 0].head(2)
    up_text = join_list([describe(f, v) for f, v in zip(up["Feature"], up["Customer_Value"])])
    down_text = join_list([describe(f, v) for f, v in zip(down["Feature"], down["Customer_Value"])])

    flagged = probability >= threshold
    lines = [
        f"The model estimates a **{probability:.1%}** chance of repayment difficulty for this applicant. "
        f"The decision threshold is {threshold:.2f}, so the applicant is "
        f"**{'flagged as higher risk' if flagged else 'not flagged as higher risk'}**. "
        f"On average, applicants in the data have a baseline of {shap_result['baseline']:.1%}.",
    ]
    if up_text:
        lines.append(f"According to SHAP, the features that pushed the estimate up the most were {up_text}.")
    if down_text:
        lines.append(f"The features that pushed it down the most were {down_text}.")

    agreement = compare_explanations(shap_result, lime_result)
    if lime_result["local_fidelity_r2"] < 0.3:
        lines.append(
            f"LIME gives a second opinion, but its local fidelity is low (R\u00b2 = {lime_result['local_fidelity_r2']:.2f}), "
            f"so for this applicant SHAP is the more dependable explanation. "
            f"The two methods share {len(agreement['shared'])} of their top 3 features."
        )
    else:
        lines.append(
            f"LIME's simple model copies the real model reasonably well here (R\u00b2 = {lime_result['local_fidelity_r2']:.2f}). "
            f"The two methods share {len(agreement['shared'])} of their top 3 features."
        )
    for line in lines:
        st.write(line)

    with st.expander("Limitations: how to read these explanations"):
        st.markdown(
            "- **These are not causes.** SHAP and LIME describe how the model behaves, not what "
            "causes repayment problems in real life. Changing a feature in real life may not change the outcome.\n"
            "- **Correlated features share credit.** Many features move together (for example the three "
            "external credit scores), so the credit between them can be split in different ways.\n"
            "- **SHAP depends on the background data.** The baseline is the average prediction on the "
            "background data used to build the explainer, and the numbers are on the probability scale.\n"
            "- **LIME is local and approximate.** It fits a simple model around one applicant using random "
            "samples, groups numbers into ranges, and can change a little between runs. "
            "Check its local fidelity (R\u00b2) before trusting it.\n"
            "- **The threshold is a trade-off.** A lower threshold catches more risky applicants but raises "
            "more false alarms. 0.15 was chosen when the model was built.\n"
            "- **Limited range.** The model was trained on one dataset (Home Credit applications). "
            "Inputs far from that data, or from another country or time, may not be reliable.\n"
            "- **Fairness.** This app does not check fairness across groups. This is a student "
            "project and must not be used for real lending decisions."
        )


if "shap_result" in st.session_state and "lime_result" in st.session_state:
    show_summary_section(
        st.session_state["probability"], threshold,
        st.session_state["shap_result"], st.session_state["lime_result"],
    )
