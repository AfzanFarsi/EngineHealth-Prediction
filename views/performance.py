import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

import config as cfg
from src import app_data, ui
from src import visualization as viz
from src.evaluate import regression_metrics

st.title("Model Performance")
subset = app_data.current_subset()
if subset not in app_data.available_subsets():
    st.warning(app_data.missing_artifacts_message(subset)); st.stop()

summ = app_data.summary(subset)
best = summ["best_model"]
val_t = app_data.metrics_csv(subset, "regression_validation")
test_t = app_data.metrics_csv(subset, "regression_test")
te, va, tr = (app_data.predictions(subset, k) for k in ("test", "val", "train"))
CFG = {"displayModeBar": False}

ui.kpi_row([
    ("Best model", best, "lowest validation RMSE", "#22D3EE"),
    ("Test RMSE", f"{summ['test_best']['official_RMSE']:.2f}", f"average mean-predictor: {summ['baseline_mean_predictor']['test_RMSE']:.1f}", "#3B82F6"),
    ("Test MAE / R²", f"{summ['test_best']['official_MAE']:.1f} / {summ['test_best']['official_R2']:.2f}", "cycles / 1.0 = perfect", "#A78BFA"),
    ("NASA score", f"{summ['test_best']['official_NASA_score']:.0f}", "lower is better", "#FBBF24"),
])
tabs = st.tabs(["Model comparison", "RUL prediction curves", "Actual vs predicted", "Fault-risk classification", "All subsets"])

with tabs[0]:
    st.markdown("**Validation** (after tuning; target = RUL capped at 125)")
    st.dataframe(val_t[["model", "MAE", "RMSE", "R2"]].round(3), hide_index=True, width="stretch")
    st.markdown("**Test** (official = last cycle of each engine vs `RUL_FDxxx.txt`; all-cycles = every test row)")
    st.dataframe(test_t.round(3), hide_index=True, width="stretch")
    t = test_t.rename(columns={"official_RMSE": "RMSE_test"})
    st.plotly_chart(viz.plotly_model_bars(t, "RMSE_test", "Test RMSE (lower is better)", best), width="stretch", config=CFG)
    with st.expander("Hyper-parameter tuning (GroupKFold: folds never split an engine)"):
        st.dataframe(app_data.metrics_csv(subset, "tuning"), hide_index=True, width="stretch")

with tabs[1]:
    split = st.radio("Data", ["Test (official engines)", "Validation (held-out training engines)"], horizontal=True, key="curve_split")
    d = te if split.startswith("Test") else va
    units = sorted(d["unit"].unique())
    last = te[te["is_last_cycle"]].set_index("unit")["rul_true"]
    start = viz.pick_engines(last, 4)[1] if split.startswith("Test") else units[0]
    c1, c2 = st.columns([1, 3])
    eng = c1.selectbox("Engine", units, index=units.index(start), key="curve_engine")
    models = [c.replace("pred::", "") for c in d.columns if c.startswith("pred::")]
    pick = c1.multiselect("Models", models, default=models, key="curve_models")
    g = d[d["unit"] == eng].sort_values("cycle")
    c2.plotly_chart(viz.plotly_rul_curve(g, {m: f"pred::{m}" for m in pick}, f"Engine {eng}: predicted RUL vs ground truth"),
                    width="stretch", config=CFG)
    st.caption(f"Ground truth: validation = real run-to-failure RUL; test = derived from the official RUL file. Both capped at {cfg.RUL_CAP}.")

with tabs[2]:
    split = st.radio("Split", ["Training (in-sample)", "Validation", "Test (last cycle, official)"], horizontal=True, key="avp_split")
    pc = f"pred::{best}"
    if split.startswith("Training"):
        yt, yp = np.minimum(tr["rul_true"], cfg.RUL_CAP), tr["pred"]
    elif split == "Validation":
        yt, yp = va["rul_true_capped"], va[pc]
    else:
        l = te[te["is_last_cycle"]]; yt, yp = l["rul_true"], l[pc]
    if len(yt) > 5000:
        i = np.random.RandomState(0).choice(len(yt), 5000, replace=False); yt, yp = np.asarray(yt)[i], np.asarray(yp)[i]
    m = regression_metrics(yt, yp)
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.plotly_scatter_actual_pred(yt, yp, f"{split}: RMSE {m['RMSE']:.1f} · R² {m['R2']:.2f}"), width="stretch", config=CFG)
    c2.plotly_chart(viz.plotly_residuals(yt, yp, "Residuals (predicted - actual)"), width="stretch", config=CFG)
    if split.startswith("Training"):
        st.caption("In-sample fit always looks better; judge the model on validation and test.")

with tabs[3]:
    cv = app_data.metrics_csv(subset, "classification_validation")
    ct = app_data.metrics_csv(subset, "classification_test")
    st.markdown(f"Target: **imminent fault = RUL ≤ {cfg.FAULT_THRESHOLD} cycles** (only {summ['classification']['positive_rate_train']*100:.1f} % of rows, "
                "so `class_weight='balanced'` is used). Best classifier: **" + summ["classification"]["best_model"] + "**.")
    cols = ["model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    st.markdown("**Validation**")
    st.dataframe(cv[cols].round(3), hide_index=True, width="stretch")
    which = st.radio("Test evaluation", ["all test cycles", "last cycle (official 1 row/engine)"], horizontal=True, key="clf_eval")
    sel = ct[ct["evaluation"] == which]
    st.markdown(f"**Test - {which}** (n = {int(sel['n'].iloc[0]):,}, positives = {int(sel['positives'].iloc[0]):,})")
    st.dataframe(sel[cols].round(3), hide_index=True, width="stretch")
    name = st.selectbox("Confusion matrix for", list(sel["model"]), index=list(sel["model"]).index(summ["classification"]["best_model"]), key="clf_cm")
    r = sel[sel["model"] == name].iloc[0]
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.plotly_confusion(np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]).astype(int), name), width="stretch", config=CFG)
    fpr, tpr, _ = roc_curve(te["risk_true"], te["risk_score"])
    f = go.Figure(go.Scatter(x=fpr, y=tpr, line={"color": viz.PALETTE["cyan"], "width": 2.5}, name="ROC"))
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line={"color": viz.PALETTE["muted"], "dash": "dash"}, name="Chance"))
    c2.plotly_chart(viz._layout(f, f"ROC curve ({summ['classification']['best_model']})", 360, "False-positive rate", "True-positive rate"),
                    width="stretch", config=CFG)
    ui.note("Accuracy is flattered by the many healthy rows. Recall (near-failure cycles caught) and F1 are the honest indicators.")

with tabs[4]:
    rows = []
    for s in app_data.available_subsets():
        j = app_data.summary(s)
        rows.append({"Subset": s, "Conditions": j["conditions"], "Fault modes": j["fault_modes"], "Best model": j["best_model"],
                     "Test RMSE": j["test_best"]["official_RMSE"], "Test MAE": j["test_best"]["official_MAE"],
                     "Test R²": j["test_best"]["official_R2"], "NASA score": j["test_best"]["official_NASA_score"],
                     "Risk F1": j["classification"]["test_all_cycles"]["F1"], "Risk AUC": j["classification"]["test_all_cycles"]["ROC_AUC"]})
    d = pd.DataFrame(rows)
    st.dataframe(d.round(3), hide_index=True, width="stretch")
    if len(d) > 1:
        st.plotly_chart(viz.plotly_model_bars(d.rename(columns={"Subset": "model"}), "Test RMSE", "Test RMSE by subset"),
                        width="stretch", config=CFG)
    ui.note("FD002/FD004 (six operating conditions) and FD003/FD004 (two fault modes) are harder. Each subset is trained and evaluated separately.")
