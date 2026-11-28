import pandas as pd
import streamlit as st

import config as cfg
from src import app_data, ui

st.title("About the Project")

ui.section("Problem statement")
st.markdown(
    "**EngineHealth - Aero Piston Engine Fault Prediction**\n\n"
    "> MALE UAV piston engines rely on scheduled maintenance instead of condition-based prediction, risking in-flight failures "
    "and unnecessary servicing. Build a supervised regression model that predicts remaining useful life (RUL) or imminent-fault "
    "probability from engine sensor time-series. Deliverable: trained model + RUL prediction curves vs. ground truth.")
ui.section("Objectives")
st.markdown("- Predict **Remaining Useful Life** (regression).\n"
            f"- Flag **imminent faults** (classification: RUL ≤ {cfg.FAULT_THRESHOLD} cycles).\n"
            "- Compare three models fairly on all four NASA subsets, without data leakage.\n"
            "- Explain predictions and provide a simple monitoring website.")

ui.section("Dataset information")
st.markdown("Each row is one flight cycle: engine id, cycle, 3 operating settings and 21 sensors. Training engines run to failure; "
            "test engines stop earlier and `RUL_FDxxx.txt` gives the true remaining cycles.")
rows = []
for s, info in cfg.SUBSETS.items():
    try:
        tr, te = app_data.raw_train(s), app_data.raw_test(s)
        rows.append({"Subset": s, "Operating conditions": info["conditions"], "Fault modes": info["fault_modes"],
                     "Train engines": tr["unit"].nunique(), "Test engines": te["unit"].nunique()})
    except FileNotFoundError:
        rows.append({"Subset": s, "Operating conditions": info["conditions"], "Fault modes": info["fault_modes"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

ui.section("Methodology")
st.markdown(
    f"1. **Target:** training RUL = last cycle − current cycle, capped at {cfg.RUL_CAP}.\n"
    "2. **Preprocessing** (fitted on training engines only): operating-condition clusters, constant-sensor removal, per-condition z-score, "
    "correlation-based sensor selection.\n"
    f"3. **Features:** per sensor the current value, rolling mean, rolling spread and trend over {cfg.WINDOW} cycles (only past data).\n"
    "4. **Split:** 80/20 by *engine*, tuning with GroupKFold.\n"
    "5. **Models:** Ridge Regression, Random Forest, Gradient Boosting (tuned); best = lowest validation RMSE.\n"
    "6. **Test:** re-fit on all training engines, score once on the official test set.")

ui.section("The three models")
rows = []
for s in app_data.available_subsets():
    j = app_data.summary(s)
    rows.append({"Subset": s, "Best RUL model": j["best_model"], "Best risk classifier": j["classification"]["best_model"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.markdown("| Model | Regression (RUL) | Classification (risk) | Idea |\n|---|---|---|---|\n"
            "| Linear | Ridge Regression | Logistic Regression | straight-line relationship, fast and easy to read |\n"
            "| Bagging | Random Forest | Random Forest | many trees averaged, stable |\n"
            "| Boosting | Gradient Boosting | Gradient Boosting | trees built one after another, each fixing the last |")

ui.section("Technology stack")
st.markdown(ui.pills(["Python", "pandas", "NumPy", "scikit-learn", "statsmodels", "SHAP", "LIME", "Plotly", "Streamlit", "Joblib"]),
            unsafe_allow_html=True)
