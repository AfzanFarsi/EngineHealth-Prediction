import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as cfg
from src import app_data, ui
from src import visualization as viz
from src.preprocessing import pca_analysis

st.title("Sensor Analytics")
subset = app_data.current_subset()
if subset not in app_data.available_subsets():
    st.warning(app_data.missing_artifacts_message(subset)); st.stop()

train = app_data.raw_train(subset)
bundle = app_data.rul_bundle(subset)
pre = bundle["preprocessor"]
sensors = pre.sensors_
fmt = lambda s: f"{s} · {cfg.SENSOR_DESCRIPTIONS[s]}"
CFG = {"displayModeBar": False}

tabs = st.tabs(["Sensor trends", "Correlation & distributions", "Feature importance",
                "Operating conditions & PCA", "Time series & data quality"])

# ------------------------------------------------------------ trends --------
with tabs[0]:
    c1, c2 = st.columns([1, 3])
    sensor = c1.selectbox("Sensor", sensors, format_func=fmt, key="an_sensor")
    mode = c1.radio("Values", ["Raw", "Condition-normalised"], key="an_mode")
    units = sorted(train["unit"].unique())
    pick = c1.multiselect("Engines", units, default=units[:4], key="an_units")
    data = train if mode == "Raw" else pre.transform(train)
    fig = go.Figure()
    for i, u in enumerate(pick):
        g = data[data["unit"] == u]
        fig.add_trace(go.Scatter(x=g["cycle"], y=g[sensor], name=f"Engine {u}", mode="lines",
                                 line={"color": viz.SERIES[i % 6], "width": 1.6}))
    c2.plotly_chart(viz._layout(fig, f"{fmt(sensor)} ({mode.lower()})", 380, "Operating cycle", sensor),
                    width="stretch", config=CFG)
    if mode == "Raw" and cfg.SUBSETS[subset]["conditions"] > 1:
        c2.caption("With six operating conditions the raw signal jumps between levels and hides the slow degradation. "
                   "Switch to *Condition-normalised* to see the trend.")

    st.markdown("**Degradation curves** - average of all training engines, aligned at failure (right side = failure)")
    d = pre.transform(train).assign(rul=train["rul"].to_numpy())
    d = d[d["rul"] <= 200]
    chosen = st.multiselect("Sensors", sensors, default=sensors[:4], format_func=fmt, key="an_deg")
    fig = go.Figure()
    for i, s in enumerate(chosen):
        g = d.groupby("rul")[s].mean().reset_index()
        fig.add_trace(go.Scatter(x=g["rul"], y=g[s], name=s, line={"color": viz.SERIES[i % 6], "width": 2}))
    fig.update_xaxes(autorange="reversed")
    st.plotly_chart(viz._layout(fig, "", 360, "Remaining useful life (cycles)", "Normalised sensor (z-score)"),
                    width="stretch", config=CFG)

# ----------------------------------------------- correlation + distributions -
with tabs[1]:
    method = st.radio("Correlation method", ["pearson", "spearman"], horizontal=True, key="an_corr")
    corr = train[sensors + ["rul"]].corr(method=method)
    st.plotly_chart(viz.plotly_heatmap(corr, f"{subset} - {method.title()} correlation (raw sensors vs RUL)"),
                    width="stretch", config=CFG)
    top = corr["rul"].drop("rul").sort_values(key=abs, ascending=False).head(8).reset_index()
    top.columns = ["Sensor", f"{method} r with RUL"]
    top["Meaning"] = top["Sensor"].map(cfg.SENSOR_DESCRIPTIONS)
    st.dataframe(top.round(3), hide_index=True, width="stretch")

    st.markdown("**Distribution:** early life vs near failure (a good sensor shows two shifted humps)")
    sensor = st.selectbox("Sensor", sensors, format_func=fmt, key="an_dist_sensor")
    dd = pre.transform(train).assign(rul=train["rul"].to_numpy())
    fig = go.Figure()
    for name, mask, col in [("Early life (RUL > 100)", dd["rul"] > 100, viz.PALETTE["blue"]),
                            (f"Near failure (RUL ≤ {cfg.FAULT_THRESHOLD})", dd["rul"] <= cfg.FAULT_THRESHOLD, viz.PALETTE["red"])]:
        fig.add_trace(go.Histogram(x=dd.loc[mask, sensor], name=name, opacity=0.65, marker_color=col, nbinsx=50))
    fig.update_layout(barmode="overlay")
    st.plotly_chart(viz._layout(fig, "", 340, "z-score", "Count"), width="stretch", config=CFG)

# ----------------------------------------------------- feature importance ----
with tabs[2]:
    gs = app_data.metrics_csv(subset, "shap_global")
    pi = app_data.metrics_csv(subset, "permutation_importance")
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.plotly_bar_h(gs.head(12), "mean_abs_shap", "feature", f"SHAP importance ({bundle['explain_model_name']})"),
                    width="stretch", config=CFG)
    c2.plotly_chart(viz.plotly_bar_h(pi.head(12), "importance", "feature", "Permutation importance (RMSE increase)", viz.PALETTE["blue"]),
                    width="stretch", config=CFG)
    sens = gs.groupby("sensor")["mean_abs_shap"].sum().sort_values(ascending=False).head(10).reset_index()
    sens["meaning"] = sens["sensor"].map(lambda s: cfg.SENSOR_DESCRIPTIONS.get(s, "Operating cycle count"))
    st.markdown("**Importance per physical sensor**")
    st.dataframe(sens.rename(columns={"sensor": "Sensor", "mean_abs_shap": "Σ mean |SHAP|", "meaning": "Meaning"}).round(3),
                 hide_index=True, width="stretch")

# ------------------------------------------------- operating conditions + PCA -
with tabs[3]:
    n = cfg.SUBSETS[subset]["conditions"]
    st.markdown(f"**{subset}** has **{n} operating condition(s)** (altitude, Mach number, throttle angle).")
    s = train.sample(min(6000, len(train)), random_state=1)
    cond = pre._condition(s)
    fig = go.Figure()
    for k in sorted(set(cond)):
        m = cond == k
        fig.add_trace(go.Scatter(x=s.loc[m, "op1"], y=s.loc[m, "op2" if n > 1 else "op3"], mode="markers",
                                 name=f"Condition {k + 1}", marker={"size": 4, "color": viz.SERIES[k % 6], "opacity": 0.6}))
    st.plotly_chart(viz._layout(fig, "Operating settings (clusters found by K-Means)" if n > 1 else "Operating settings (one condition)",
                                340, "op1 (altitude)", "op2 (Mach)" if n > 1 else "op3"), width="stretch", config=CFG)
    if n > 1:
        sensor = st.selectbox("Compare a sensor", sensors, format_func=fmt, key="an_cond_sensor")
        u0 = train["unit"].iloc[0]
        norm = pre.transform(train)
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.plotly_lines(train[train["unit"] == u0], "cycle", [sensor], "Raw (dominated by conditions)"), width="stretch", config=CFG)
        c2.plotly_chart(viz.plotly_lines(norm[norm["unit"] == u0], "cycle", [sensor], "After per-condition normalisation"), width="stretch", config=CFG)
    else:
        ui.note("One operating condition, so a single global standardisation is enough.")

    st.markdown("**PCA** (dimensionality reduction; analysis only, the models use the original sensors)")
    pca, xy = pca_analysis(pre.transform(train), sensors)
    ev = np.cumsum(pca.explained_variance_ratio_)
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=list(range(1, len(ev) + 1)), y=ev, mode="lines+markers", line={"color": viz.PALETTE["cyan"]}))
    fig.add_hline(y=0.95, line={"dash": "dash", "color": viz.PALETTE["amber"]})
    c1.plotly_chart(viz._layout(fig, "Cumulative explained variance", 320, "Components", ""), width="stretch", config=CFG)
    idx = np.random.RandomState(0).choice(len(xy), min(5000, len(xy)), replace=False)
    fig2 = go.Figure(go.Scattergl(x=xy[idx, 0], y=xy[idx, 1], mode="markers",
                                  marker={"size": 4, "color": np.minimum(train["rul"].to_numpy()[idx], cfg.RUL_CAP),
                                          "colorscale": "Turbo", "showscale": True, "colorbar": {"title": "RUL"}}))
    c2.plotly_chart(viz._layout(fig2, "PC1 vs PC2 coloured by RUL", 320, "PC1", "PC2"), width="stretch", config=CFG)
    st.caption(f"{int(np.argmax(ev >= 0.95) + 1)} of {len(sensors)} components explain 95 % of the variance.")

# ----------------------------------------------- time series + data quality ---
with tabs[4]:
    try:
        ts = app_data.metrics_json(subset, "timeseries")
        fc = app_data.metrics_csv(subset, "ts_forecast")
    except FileNotFoundError:
        ts = None
        st.info("Run `python -m src.timeseries --all` to create the time-series results.")
    if ts:
        st.markdown(f"**Engine {ts['engine']} · sensor {ts['sensor']} ({ts['sensor_description']})** - "
                    f"one reading per cycle (regular intervals), univariate view of a multivariate dataset.")
        ui.kpi_row([
            ("ADF p-value (raw)", f"{ts['adf_pvalue_raw']:.3f}", "stationary" if ts["stationary_raw"] else "non-stationary", "#F87171"),
            ("ADF p (1st difference)", f"{ts['adf_pvalue_condition_normalised_first_difference']:.3g}", "differencing removes the trend", "#22D3EE"),
            ("Seasonality", "none" if not ts["seasonality_check"]["seasonal_pattern_present"] else "present", "so SARIMA adds nothing", "#A78BFA"),
        ])
        models = [c for c in fc.columns if c not in ("cycle", "actual", "split")]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc["cycle"], y=fc["actual"], name="Actual", line={"color": viz.PALETTE["text"], "width": 1.6}))
        fig.add_vrect(x0=int(fc.loc[fc["split"] == "holdout", "cycle"].min()), x1=fc["cycle"].max(),
                      fillcolor="rgba(251,191,36,0.07)", line_width=0, annotation_text="hold-out")
        for i, m in enumerate(models):
            fig.add_trace(go.Scatter(x=fc["cycle"], y=fc[m], name=m, line={"color": viz.SERIES[(i + 1) % 6], "width": 2}))
        st.plotly_chart(viz._layout(fig, "AR / MA / ARIMA / SARIMA forecasts (chronological split: first 80 % fit, last 20 % forecast)",
                                    380, "Operating cycle", "z-score"), width="stretch", config=CFG)
        rm = pd.DataFrame({"Model": list(ts["forecast_rmse_normalised_units"]),
                           "Hold-out RMSE": list(ts["forecast_rmse_normalised_units"].values())})
        st.dataframe(rm.round(3), hide_index=True, width="stretch")
        rb = ts["rul_baseline_comparison"]
        cmp = pd.DataFrame([{"Approach": "ARIMA on a health indicator (classical)", **rb["arima_health_indicator"]},
                            {"Approach": f"Supervised ML ({rb['supervised_best_model']['name']})",
                             **{k: v for k, v in rb["supervised_best_model"].items() if k != "name"}}])
        st.markdown("**Classical baseline vs the supervised model** (official test RUL)")
        st.dataframe(cmp.round(2), hide_index=True, width="stretch")
        ui.note("ARIMA/SARIMA model one series. Here each engine has its own start state and (FD002/FD004) switching conditions, "
                "so they can only extrapolate one sensor, not learn from the whole fleet. SARIMA needs a repeating seasonal pattern; there is none.")

    with st.expander("Data quality and sensor selection"):
        t = app_data.metrics_json(subset, "data_quality")["train"]
        st.markdown(f"{t['rows']:,} rows · {t['engines']} engines · **{t['missing_values']} missing values** · "
                    f"{t['duplicate_rows']} duplicates · engine life {t['engine_life_min']}-{t['engine_life_max']} cycles "
                    f"· constant columns: {', '.join(t['constant_columns']) or 'none'}")
        st.dataframe(app_data.metrics_csv(subset, "feature_selection").round(3), hide_index=True, width="stretch")
        st.caption("Extreme values are kept: in degradation data they are the signal, not errors.")
