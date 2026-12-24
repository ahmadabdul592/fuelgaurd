"""
FuelGuard – AI-based fuel irregularity detection and FUEL THEFT identification (prototype dashboard)

Proof-of-concept for Chapter 3, Section 3.9: replays the held-out Vehicle Energy Dataset vehicles (with simulated theft,
fraud, sensor-fault and inefficiency events) through the trained two-stage system and presents:
  * Fleet overview      – theft alerts, litres at risk, model performance
  * Vehicle view        – observed vs expected consumption and tank-level trace with event markers
  * Alerts              – ranked alerts with cause, confidence, evidence, SHAP explanation, confirm / dismiss, CSV export
  * Check a reading     – what-if theft scorer for a single parked interval
  * Evidence & tests    – study results and the automated workability tests TC1–TC8

Run:  streamlit run app.py        (needs the artifacts/ folder produced by the notebook)
"""
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import xgboost as xgb
except Exception:  # the what-if tab degrades gracefully without xgboost
    xgb = None

ART = Path(__file__).parent / "artifacts"
CLASS_NAME = {0: "Normal", 1: "Theft alert", 2: "Sensor-check notice", 3: "Efficiency advisory"}
CLASS_COLOR = {1: "#c53030", 2: "#dd6b20", 3: "#718096"}
SCEN_NAME = {"S1": "Siphoning", "S2": "Gradual drain", "S3": "Fraudulent refuel record", "S4": "Sensor fault", "S5": "Inefficiency"}
NICE = {
    "gap_loss_L": "Litres lost while parked", "gap_loss_pct": "Parked loss (% of tank)", "gap_loss_rate_Lph": "Parked loss rate (L/h)",
    "gap_loss_cum5": "Parked loss, last 5 stops (L)", "gap_loss_cum10": "Parked loss, last 10 stops (L)", "loss_events5": "Loss events in last 5 stops",
    "trip_mismatch_L": "Tank-vs-fuel mismatch during trip (L)", "mismatch_abs_cum3": "Recent mismatch magnitude (L)", "refuel_flag": "Refuel recorded",
    "refuel_log_L": "Refuel logged (L)", "refuel_excess_L": "Logged refuel minus actual rise (L)", "refuel_excess_pct": "Refuel excess (%)",
    "resid_L": "Fuel used minus expected (L)", "resid_ratio": "Consumption vs expected (ratio)", "resid_cum3": "Cumulative residual, 3 trips (L)",
    "resid_cum5": "Cumulative residual, 5 trips (L)", "resid_std5": "Residual variability", "fuel_obs_L": "Fuel used on trip (L)", "fuel_exp_L": "Expected fuel for trip (L)",
    "l100_obs": "Trip L/100 km", "gap_hours": "Parked time (h)", "dur_min": "Trip duration (min)", "dist_km": "Trip distance (km)", "spd_mean": "Mean speed (km/h)",
    "idle_ratio": "Idling share", "load_mean": "Engine load (%)", "rpm_mean": "Engine RPM",
}
nice = lambda f: NICE.get(f, f.replace("_", " "))

st.set_page_config(page_title="FuelGuard – Fuel Theft Detection", page_icon="⛽", layout="wide")


# ----------------------------------------------------------------------------------------------------------------------
# Data loading (with a synthetic fallback so the app can always be deployed and demonstrated)
# ----------------------------------------------------------------------------------------------------------------------
def make_demo():
    """Small synthetic replay used only if artifacts/ is missing (clearly flagged in the UI)."""
    rng = np.random.default_rng(1)
    feats = ["gap_loss_L", "refuel_excess_L", "trip_mismatch_L", "resid_ratio", "gap_hours", "gap_loss_cum5"]
    rows = []
    for v in range(1, 9):
        t0 = pd.Timestamp("2018-01-01")
        lvl = 50.0
        for i in range(140):
            t0 += pd.Timedelta(hours=float(rng.uniform(2, 30)))
            fuel = float(rng.uniform(.3, 2.5)); exp = fuel * float(rng.normal(1, .04))
            sc = ""; loss = max(float(rng.normal(0, .25)), 0); mm = float(rng.normal(0, .2)); red = 0.0; lab = 0; ex = 0.0
            r = rng.random()
            if r < .03: sc, lab, red = "S1", 1, float(rng.uniform(3, 15)); loss += red
            elif r < .045: sc, lab, mm, loss = "S4", 2, float(rng.choice([-1, 1]) * rng.uniform(3, 7)), loss + float(rng.uniform(3, 7))
            elif r < .06: sc, lab, fuel = "S5", 3, fuel * 1.25
            lvl = lvl - fuel - loss
            if lvl < 12: lvl = 50.0
            p_t = 1 / (1 + np.exp(-(loss - 2.0) * 2.5 + abs(mm) * 1.6)); p_s = min(abs(mm) / 8, .9) if lab == 2 else .02
            p_i = .8 if lab == 3 else .02; p_n = max(1 - p_t - p_s - p_i, 0.01)
            tot = p_n + p_t + p_s + p_i
            d = dict(unit_id=len(rows), veh=v, trip=i, week=int((t0 - pd.Timestamp("2017-11-01")).days // 7), start_dt=t0.strftime("%Y-%m-%d %H:%M"),
                     lat=42.28 + rng.normal(0, .03), lon=-83.74 + rng.normal(0, .03), cap_l_used=50.0, lvl_s_obs=lvl + loss, lvl_e_obs=lvl, lvl_s_true=lvl + loss - mm,
                     lvl_e_true=lvl, removed_L=red, label=lab, scenario=sc, event_id=-1, s1=min(.95, .2 + .7 * (lab > 0) + .1 * rng.random()),
                     p_normal=p_n / tot, p_theft=p_t / tot, p_sensor=p_s / tot, p_ineff=p_i / tot, gap_loss_L=loss, refuel_excess_L=ex, trip_mismatch_L=mm,
                     resid_ratio=(fuel - exp) / exp, gap_hours=float(rng.uniform(1, 30)), gap_loss_cum5=loss, fuel_obs_L=fuel, fuel_exp_L=exp, refuel_log_L=0.0,
                     raw_drop_L=loss, dur_min=float(rng.uniform(4, 40)), dist_km=float(rng.uniform(2, 30)), label_name=["normal", "theft", "sensor_fault", "inefficiency"][lab])
            for f in feats: d["shap__" + f] = d[f] * (0.6 if f in ("gap_loss_L", "gap_loss_cum5") else 0.05)
            rows.append(d)
    df = pd.DataFrame(rows)
    meta = dict(tau1=0.3, tau2_f1=0.5, tau2_budget=0.5, features=[], feature_median={}, feature_p01={}, feature_p99={}, main_table=[], seeds_table=[], hypotheses=[],
                ablation=[], sensitivity=[], robustness=[], shap_global={}, scenario_counts=[], sim_config={}, n_units=len(df), n_vehicles=df.veh.nunique(),
                vehicle_weeks=int(df.groupby("veh").week.nunique().sum()), fa_budget_per_vehicle_week=0.02, classes={}, versions={})
    return df, meta, True


@st.cache_data(show_spinner=False)
def load_data():
    rp, mp = ART / "replay.csv.gz", ART / "meta.json"
    if not (rp.exists() and mp.exists()):
        return make_demo()
    df = pd.read_csv(rp); meta = json.load(open(mp))
    return df, meta, False


@st.cache_resource(show_spinner=False)
def load_booster():
    p = ART / "xgb_cause_classifier.json"
    if xgb is None or not p.exists():
        return None
    b = xgb.Booster(); b.load_model(str(p)); return b


# ----------------------------------------------------------------------------------------------------------------------
# Decision logic (identical to route() in the notebook, Figure 3.7)
# ----------------------------------------------------------------------------------------------------------------------
def route(s1, P, tau1, tau2):
    cls = np.zeros(len(s1), int); flag = s1 >= tau1
    theft = flag & (P[:, 1] >= tau2); other = flag & ~theft
    best = np.where(P[:, 2] >= P[:, 3], 2, 3); pbest = np.maximum(P[:, 2], P[:, 3])
    sel = other & (pbest > P[:, 0]); cls[sel] = best[sel]; cls[theft] = 1
    return cls


def build_alerts(df, tau1, tau2, price):
    P = df[["p_normal", "p_theft", "p_sensor", "p_ineff"]].values
    out = df.copy(); out["cls"] = route(out.s1.values, P, tau1, tau2)
    out["alert_type"] = out.cls.map(CLASS_NAME)
    out["confidence"] = np.select([out.cls == 1, out.cls == 2, out.cls == 3], [out.p_theft, out.p_sensor, out.p_ineff], 0.0)
    out["litres_at_risk"] = np.where(out.cls == 1, np.maximum(out.gap_loss_L, out.refuel_excess_L).clip(lower=0), 0.0)
    out["value_at_risk"] = out.litres_at_risk * price
    w = out.cls.map({1: 1.0, 2: 0.25, 3: 0.15}).fillna(0)
    out["severity"] = w * out.confidence * (1 + out.litres_at_risk / 5)
    out["dt"] = pd.to_datetime(out.start_dt)
    return out


def evidence_text(r):
    if r.cls == 1 and r.refuel_excess_L > 1.0:
        return (f"A refuel of {r.refuel_log_L:.1f} L was logged, but the tank level only rose by {r.refuel_log_L - r.refuel_excess_L:.1f} L "
                f"– {r.refuel_excess_L:.1f} L ({r.refuel_excess_pct:.0f} %) of the recorded fuel is unaccounted for. This pattern indicates a fraudulent or inflated refuel record.")
    if r.cls == 1:
        extra = f" It follows {r.loss_events5:.0f} loss event(s) in the last five stops (cumulative {r.gap_loss_cum5:.1f} L), consistent with gradual drain." if r.loss_events5 >= 2 else ""
        return (f"The tank lost {r.gap_loss_L:.1f} L ({r.gap_loss_pct:.0f} % of capacity) during a {r.gap_hours:.1f} h parked interval, with no refuel recorded. "
                f"Level change during the next trip matched the fuel burned (mismatch {r.trip_mismatch_L:+.1f} L), so a gauge fault is unlikely.{extra}")
    if r.cls == 2:
        return (f"The level readings are internally inconsistent: {r.gap_loss_L:+.1f} L apparent parked change but {r.trip_mismatch_L:+.1f} L tank-vs-fuel mismatch during the trip. "
                "This points to a faulty or drifting level sensor rather than removed fuel – inspect the sender unit.")
    if r.cls == 3:
        return (f"The trip used {r.fuel_obs_L:.2f} L against {r.fuel_exp_L:.2f} L expected ({100 * r.resid_ratio:+.0f} %) with no unexplained loss while parked. "
                "This suggests inefficient operation (e.g. injector, tyres, driving style) rather than theft.")
    return "No irregularity."


def record_decision(store, unit_id, status):
    store[int(unit_id)] = dict(status=status, at=datetime.now().isoformat(timespec="seconds")); return store


def report_csv(alerts, decisions):
    cols = ["unit_id", "veh", "start_dt", "alert_type", "confidence", "litres_at_risk", "value_at_risk", "severity", "gap_hours", "gap_loss_L", "refuel_excess_L", "lat", "lon"]
    r = alerts[alerts.cls > 0][cols].copy()
    r["decision"] = r.unit_id.map(lambda i: decisions.get(int(i), {}).get("status", "open"))
    r["decided_at"] = r.unit_id.map(lambda i: decisions.get(int(i), {}).get("at", ""))
    return r.sort_values("severity", ascending=False).to_csv(index=False)


# ----------------------------------------------------------------------------------------------------------------------
df_all, meta, DEMO = load_data()
df_all["scenario"] = df_all["scenario"].fillna("")
if "decisions" not in st.session_state:
    st.session_state.decisions = {}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("⛽ FuelGuard")
    st.caption("AI-based fuel theft identification – research prototype")
    if DEMO:
        st.warning("artifacts/ not found – showing **synthetic demo data**. Run the notebook to generate the real replay.")
    st.subheader("Alert sensitivity")
    policy = st.radio("Operating policy", ["Balanced (F1-optimal)", f"Low false alarms (≤ {meta['fa_budget_per_vehicle_week']} / vehicle-week)", "Custom"], index=0)
    tau2 = meta["tau2_f1"] if policy.startswith("Balanced") else meta["tau2_budget"]
    tau1 = meta["tau1"]
    if policy == "Custom":
        tau2 = st.slider("Theft probability threshold (τ₂)", 0.05, 0.99, float(round(meta["tau2_f1"], 2)), 0.01)
        tau1 = st.slider("Stage-1 anomaly gate (τ₁)", 0.0, 0.99, float(round(meta["tau1"], 2)), 0.01)
    st.caption(f"τ₁ = {tau1:.2f} · τ₂ = {tau2:.2f}")
    price = st.number_input("Fuel price per litre (₦) – illustrative, edit", min_value=0.0, value=1000.0, step=50.0)
    dmin, dmax = df_all.start_dt.min()[:10], df_all.start_dt.max()[:10]
    d0, d1 = pd.Timestamp(dmin).date(), pd.Timestamp(dmax).date()
    upto = st.slider("Replay up to date", d0, d1, d1, help="Simulates a live stream: only data up to this date is visible.")
    st.divider()
    st.caption("Held-out vehicles only. Events are **simulated** figures show method feasibility, not field accuracy.")

df = df_all[pd.to_datetime(df_all.start_dt).dt.date <= upto].copy()
alerts = build_alerts(df, tau1, tau2, price)
A = alerts[alerts.cls > 0]
dec = st.session_state.decisions

st.title("Fuel theft detection dashboard")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Fleet overview", "Vehicle view", "Alerts", "Check a reading", "Evidence & tests"])

# ---------------------------------------------------------------- 1. Fleet overview
with tab1:
    th = A[A.cls == 1]
    open_th = th[~th.unit_id.map(lambda i: int(i) in dec)]
    c = st.columns(5)
    c[0].metric("Vehicles monitored", f"{df.veh.nunique()}")
    c[1].metric("Trips analysed", f"{len(df):,}")
    c[2].metric("Open theft alerts", f"{len(open_th)}", help="Theft alerts not yet confirmed or dismissed")
    c[3].metric("Litres at risk", f"{th.litres_at_risk.sum():,.0f} L")
    c[4].metric("Value at risk", f"₦{th.value_at_risk.sum():,.0f}")
    left, right = st.columns([3, 2])
    with left:
        wk = alerts.assign(month=alerts.dt.dt.to_period("M").astype(str))
        m = wk[wk.cls > 0].groupby(["month", "alert_type"]).size().reset_index(name="n")
        fig = go.Figure()
        for k in (1, 2, 3):
            s = m[m.alert_type == CLASS_NAME[k]]; fig.add_bar(x=s.month, y=s.n, name=CLASS_NAME[k], marker_color=CLASS_COLOR[k])
        fig.update_layout(barmode="stack", title="Alerts per month by routed cause", height=340, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with right:
        top = th.groupby("veh").agg(theft_alerts=("unit_id", "size"), litres=("litres_at_risk", "sum"), value=("value_at_risk", "sum")).sort_values("litres", ascending=False).head(8)
        st.markdown("**Vehicles with the most litres at risk**")
        st.dataframe(top.round(1).rename(columns={"theft_alerts": "theft alerts", "litres": "litres at risk", "value": "₦ at risk"}), width="stretch")
    st.markdown("**Detector performance on the held-out vehicles** (theft class, validation-tuned operating point)")
    if meta["main_table"]:
        mt = pd.DataFrame(meta["main_table"]); mt = mt[mt.policy == "F1-opt"].sort_values("f1", ascending=False)
        st.dataframe(mt[["system", "precision", "recall", "f1", "pr_auc", "event_recall", "latency_h_median", "fa_per_vehicle_week", "recall_S3"]].rename(columns={
            "latency_h_median": "median latency (h)", "fa_per_vehicle_week": "false alarms / vehicle-week", "recall_S3": "recall: fraud refuel (S3)"}).round(3),
            hide_index=True, width="stretch")
        st.caption("The fixed-threshold rule only reads the level drop, so it cannot see refuel fraud (S3) and mistakes sensor faults for theft. Latency is measured to the first trip after the event.")
    else:
        st.info("Performance table is available once the notebook artifacts are present.")

# ---------------------------------------------------------------- 2. Vehicle view
with tab2:
    vc = A[A.cls == 1].veh.value_counts()
    veh_list = list(vc.index) + [v for v in sorted(df.veh.unique()) if v not in vc.index]
    veh = st.selectbox("Vehicle", veh_list, format_func=lambda v: f"Vehicle {v}  ·  {int(vc.get(v, 0))} theft alert(s)")
    show_truth = st.checkbox("Show simulated ground-truth events (for validation)", value=True)
    V = alerts[alerts.veh == veh].sort_values("dt").reset_index(drop=True)
    st.caption(f"{len(V)} trips · tank capacity assumed {V.cap_l_used.iloc[0]:.0f} L")
    f1 = go.Figure()
    f1.add_scatter(x=V.dt, y=V.fuel_obs_L, mode="lines+markers", name="Observed fuel used", line=dict(color="#2b6cb0"), marker=dict(size=4))
    f1.add_scatter(x=V.dt, y=V.fuel_exp_L, mode="lines", name="Expected fuel (model)", line=dict(color="#a0aec0", dash="dash"))
    for k in (2, 3):
        s = V[V.cls == k]; f1.add_scatter(x=s.dt, y=s.fuel_obs_L, mode="markers", name=CLASS_NAME[k], marker=dict(color=CLASS_COLOR[k], size=11, symbol="diamond"))
    f1.update_layout(title="Observed vs expected consumption per trip", height=300, margin=dict(t=45, b=10), yaxis_title="litres per trip", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(f1, width="stretch")
    f2 = go.Figure()
    f2.add_scatter(x=V.dt, y=V.lvl_s_obs, mode="lines", line=dict(shape="hv", color="#2b6cb0"), name="Tank level at trip start (sensor)")
    f2.add_scatter(x=V.dt, y=V.lvl_e_obs, mode="lines", line=dict(shape="hv", color="#63b3ed", dash="dot"), name="Tank level at trip end (sensor)")
    rf = V[V.refuel_log_L > 0]
    f2.add_scatter(x=rf.dt, y=rf.lvl_s_obs, mode="markers", name="Refuel logged", marker=dict(symbol="triangle-up", size=10, color="#2f855a"))
    t_ = V[V.cls == 1]
    f2.add_scatter(x=t_.dt, y=t_.lvl_s_obs, mode="markers", name="THEFT ALERT", marker=dict(symbol="star", size=15, color="#c53030", line=dict(width=1, color="white")),
                   hovertext=[f"{r.confidence:.0%} · {r.litres_at_risk:.1f} L" for r in t_.itertuples()])
    for k in (2, 3):
        s = V[V.cls == k]; f2.add_scatter(x=s.dt, y=s.lvl_s_obs, mode="markers", name=CLASS_NAME[k], marker=dict(symbol="diamond", size=10, color=CLASS_COLOR[k]))
    if show_truth:
        g = V[V.scenario != ""]
        f2.add_scatter(x=g.dt, y=g.lvl_s_obs - 0.0, mode="markers", name="Injected event (truth)", marker=dict(symbol="x", size=9, color="black"),
                       hovertext=[SCEN_NAME.get(s, s) for s in g.scenario])
    f2.update_layout(title="Tank-level trace with alerts", height=360, margin=dict(t=45, b=10), yaxis_title="litres", legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(f2, width="stretch")

# ---------------------------------------------------------------- 3. Alerts
with tab3:
    types = st.multiselect("Alert types", [CLASS_NAME[k] for k in (1, 2, 3)], default=[CLASS_NAME[1]])
    L = A[A.alert_type.isin(types)].sort_values("severity", ascending=False).copy()
    L["status"] = L.unit_id.map(lambda i: dec.get(int(i), {}).get("status", "open"))
    st.write(f"**{len(L)} alert(s)** ranked by severity (confidence × litres at risk)")
    if len(L) == 0:
        st.info("No alerts for this selection and date range.")
    else:
        view = L[["unit_id", "start_dt", "veh", "alert_type", "confidence", "litres_at_risk", "value_at_risk", "severity", "status"]].rename(columns={
            "unit_id": "alert id", "start_dt": "time", "veh": "vehicle", "alert_type": "type", "litres_at_risk": "litres", "value_at_risk": "₦ at risk"})
        st.dataframe(view.round(2), hide_index=True, width="stretch", height=260)
        pick = st.selectbox("Open alert", L.unit_id.tolist(), format_func=lambda i: f"#{int(i)} · vehicle {int(L[L.unit_id == i].veh.iloc[0])} · {L[L.unit_id == i].start_dt.iloc[0]} · "
                                                                              f"{L[L.unit_id == i].alert_type.iloc[0]}")
        r = L[L.unit_id == pick].iloc[0]
        a, b = st.columns([3, 2])
        with a:
            st.subheader(f"{r.alert_type} – vehicle {int(r.veh)}")
            st.write(f"**Confidence {r.confidence:.0%}** · {r.start_dt}")
            st.info(evidence_text(r))
            ev = pd.DataFrame({"Evidence": ["Parked time (h)", "Level before parking (L)", "Level at next start (L)", "Litres lost while parked", "Refuel logged (L)",
                                            "Logged − actual refuel (L)", "Tank-vs-fuel mismatch on trip (L)", "Fuel used vs expected (L)"],
                               "Value": [f"{r.gap_hours:.1f}", "—" if r.refuel_flag else f"{r.lvl_s_obs + r.gap_loss_L:.1f}", f"{r.lvl_s_obs:.1f}", f"{r.gap_loss_L:.1f}", f"{r.refuel_log_L:.1f}",
                                         f"{r.refuel_excess_L:.1f}", f"{r.trip_mismatch_L:+.1f}", f"{r.fuel_obs_L:.2f} vs {r.fuel_exp_L:.2f}"]})
            st.dataframe(ev, hide_index=True, width="stretch")
            if show_truth:
                st.caption(f"Ground truth (simulation): {SCEN_NAME.get(r.scenario, 'no injected event')}" + (f" – {r.removed_L:.1f} L" if r.removed_L > 0 else ""))
            st.markdown("**Location where the vehicle was parked**"); st.map(pd.DataFrame({"lat": [r.lat], "lon": [r.lon]}), zoom=12)
        with b:
            st.subheader("Why was it flagged?")
            sh = {c[6:]: r[c] for c in r.index if c.startswith("shap__")}
            if sh:
                s = pd.Series(sh); s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
                fig = go.Figure(go.Bar(x=s.values, y=[f"{nice(k)} = {r[k]:.2f}" for k in s.index], orientation="h", marker_color=["#c53030" if v > 0 else "#2b6cb0" for v in s.values]))
                fig.update_layout(height=360, margin=dict(l=0, t=10, b=10), xaxis_title="SHAP contribution to THEFT score (red ↑ raises risk)")
                st.plotly_chart(fig, width="stretch")
            P = r[["p_normal", "p_theft", "p_sensor", "p_ineff"]].astype(float)
            st.dataframe(pd.DataFrame({"cause": ["normal", "theft", "sensor fault", "inefficiency"], "probability": P.values}).round(3), hide_index=True, width="stretch")
            st.write(f"Current status: **{dec.get(int(pick), {}).get('status', 'open')}**")
            c1, c2 = st.columns(2)
            if c1.button("✅ Confirm", key=f"c{pick}", width="stretch"): record_decision(dec, pick, "confirmed"); st.rerun()
            if c2.button("✖ Dismiss", key=f"d{pick}", width="stretch"): record_decision(dec, pick, "dismissed"); st.rerun()
    st.download_button("⬇ Export alert report (CSV)", report_csv(alerts, dec), file_name="fuel_alert_report.csv", mime="text/csv")
    if dec:
        conf = sum(v["status"] == "confirmed" for v in dec.values()); dis = sum(v["status"] == "dismissed" for v in dec.values())
        st.caption(f"Decisions stored for retraining: {conf} confirmed, {dis} dismissed (kept in this session; the report export includes them).")

# ---------------------------------------------------------------- 4. What-if
with tab4:
    st.subheader("Check a parked interval")
    st.write("Enter what the tank sensor and refuel log showed. The classifier returns the probability of **theft** versus **sensor fault** and **inefficiency**.")
    bst = load_booster()
    if bst is None or not meta["features"]:
        st.info("The classifier file (artifacts/xgb_cause_classifier.json) or xgboost is not available, so this tab is disabled.")
    else:
        presets = {"Siphoning (8 L)": dict(loss=8.0, hrs=9.0, logged=0.0, rise=0.0, mm=0.0, ratio=0.0, prev=0.0, nprev=0),
                   "Gradual drain (4th small loss)": dict(loss=1.6, hrs=10.0, logged=0.0, rise=0.0, mm=0.0, ratio=0.0, prev=4.5, nprev=3),
                   "Inflated refuel (+30 %)": dict(loss=0.0, hrs=6.0, logged=30.0, rise=23.0, mm=0.0, ratio=0.0, prev=0.0, nprev=0),
                   "Sensor spike": dict(loss=6.0, hrs=8.0, logged=0.0, rise=0.0, mm=-6.0, ratio=0.0, prev=0.0, nprev=0),
                   "Inefficient engine (+25 %)": dict(loss=0.0, hrs=8.0, logged=0.0, rise=0.0, mm=0.0, ratio=0.25, prev=0.0, nprev=0),
                   "Normal parking": dict(loss=0.0, hrs=8.0, logged=0.0, rise=0.0, mm=0.0, ratio=0.0, prev=0.0, nprev=0)}
        ps = st.selectbox("Start from a scenario", list(presets), key="preset"); p = presets[ps]; k = ps
        cap = float(meta["feature_median"].get("cap_l_used", 55.0)) if "cap_l_used" in meta["feature_median"] else 55.0
        c1, c2, c3 = st.columns(3)
        loss = c1.number_input("Level lost while parked (L)", -5.0, 40.0, p["loss"], 0.5, key=f"l{k}")
        hrs = c1.number_input("Parked time (h)", 0.1, 72.0, p["hrs"], 0.5, key=f"h{k}")
        cap = c1.number_input("Tank capacity (L)", 20.0, 120.0, 55.0, 5.0, key=f"cap{k}")
        logged = c2.number_input("Refuel logged (L, 0 = none)", 0.0, 120.0, p["logged"], 1.0, key=f"lg{k}")
        rise = c2.number_input("Actual level rise at refuel (L)", 0.0, 120.0, p["rise"], 1.0, key=f"r{k}")
        mm = c2.number_input("Tank-vs-fuel mismatch on next trip (L)", -15.0, 15.0, p["mm"], 0.5, key=f"m{k}", help="Level change during the trip minus fuel metered by the engine")
        ratio = c3.number_input("Trip fuel vs expected (+% as ratio)", -0.5, 1.0, p["ratio"], 0.05, key=f"ra{k}")
        prev = c3.number_input("Litres lost in the previous 4 stops", 0.0, 40.0, p["prev"], 0.5, key=f"pv{k}")
        nprev = c3.number_input("…of which loss events > 0.8 L", 0, 4, p["nprev"], 1, key=f"np{k}")
        x = dict(meta["feature_median"])
        has_ref = logged > 0
        gl = 0.0 if has_ref else loss
        x.update(gap_loss_L=gl, gap_loss_pct=100 * gl / cap, gap_hours=hrs, gap_loss_rate_Lph=gl / max(hrs, 0.05), trip_mismatch_L=mm,
                 gap_loss_cum5=gl + prev, gap_loss_cum10=gl + prev, loss_events5=nprev + (1 if gl > 0.8 else 0), mismatch_abs_cum3=abs(mm) + x.get("mismatch_abs_cum3", 0.3),
                 refuel_flag=int(has_ref), refuel_log_L=logged, refuel_excess_L=(logged - rise) if has_ref else 0.0,
                 refuel_excess_pct=100 * (logged - rise) / max(logged, 1) if has_ref else 0.0)
        exp_ = max(x.get("fuel_exp_L", 0.5), 0.05); x.update(fuel_exp_L=exp_, resid_ratio=ratio, resid_L=ratio * exp_, fuel_obs_L=exp_ * (1 + ratio), resid_cum3=ratio * exp_ * 3, resid_cum5=ratio * exp_ * 5)
        X = pd.DataFrame([[x[f] for f in meta["features"]]], columns=meta["features"])
        dm = xgb.DMatrix(X, feature_names=meta["features"])
        prob = bst.predict(dm)[0]; contrib = bst.predict(dm, pred_contribs=True)
        contrib = contrib[0, 1, :-1] if contrib.ndim == 3 else contrib[0, :-1]
        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("P(theft)", f"{prob[1]:.1%}")
            verdict = "THEFT ALERT" if prob[1] >= tau2 else ("Sensor-check" if prob[2] > max(prob[0], prob[3]) else ("Efficiency advisory" if prob[3] > prob[0] else "Normal"))
            st.markdown(f"**Verdict at τ₂ = {tau2:.2f}:** {verdict}")
            st.dataframe(pd.DataFrame({"cause": ["normal", "theft", "sensor fault", "inefficiency"], "probability": prob}).round(3), hide_index=True, width="stretch")
        with m2:
            s = pd.Series(contrib, index=meta["features"]); s = s.reindex(s.abs().sort_values(ascending=False).index).head(7)[::-1]
            fig = go.Figure(go.Bar(x=s.values, y=[f"{nice(i)} = {x[i]:.2f}" for i in s.index], orientation="h", marker_color=["#c53030" if v > 0 else "#2b6cb0" for v in s.values]))
            fig.update_layout(height=300, margin=dict(l=0, t=10, b=10), xaxis_title="contribution to theft score (log-odds)"); st.plotly_chart(fig, width="stretch")
        st.caption("Features not shown (driving context, vehicle attributes) are set to fleet medians.")

# ---------------------------------------------------------------- 5. Evidence & tests
with tab5:
    st.subheader("Workability tests (Table 3.8)")

    def run_tests():
        T = []
        req = ["veh", "start_dt", "s1", "p_theft", "p_sensor", "p_ineff", "fuel_obs_L", "fuel_exp_L", "lvl_s_obs", "label"]
        ok1 = all(c in df_all for c in req) and df_all[req].notna().all().all() and len(df_all) == meta["n_units"]
        T.append(("TC1", "Load replay data", f"schema complete, no nulls, {len(df_all):,} rows = metadata count", ok1))
        v0 = df_all.veh.iloc[0]; s = df_all[df_all.veh == v0]
        T.append(("TC2", "Observed vs expected consumption for a vehicle", f"vehicle {v0}: {len(s)} trips with both curves", bool(s.fuel_obs_L.notna().all() and s.fuel_exp_L.notna().all())))
        base = build_alerts(df_all, meta["tau1"], meta["tau2_f1"], price)
        s1 = base[base.scenario == "S1"]
        T.append(("TC3", "Siphoning event raises theft alert", f"{(s1.cls == 1).mean():.0%} of {len(s1)} siphoning events alerted (pass ≥ 80 %)", bool(len(s1) and (s1.cls == 1).mean() >= 0.8)))
        nt = base[base.scenario.isin(["S4", "S5"])]
        T.append(("TC4", "Sensor fault / inefficiency not called theft", f"{(nt.cls != 1).mean():.0%} of {len(nt)} non-theft events kept out of theft alerts (pass ≥ 85 %)", bool(len(nt) and (nt.cls != 1).mean() >= 0.85)))
        n = [int((build_alerts(df_all, meta["tau1"], t, price).cls == 1).sum()) for t in (0.2, 0.5, 0.9)]
        T.append(("TC5", "Threshold changes alert count consistently", f"theft alerts at τ₂ = 0.2 / 0.5 / 0.9: {n[0]} ≥ {n[1]} ≥ {n[2]}", n[0] >= n[1] >= n[2]))
        th_ = base[base.cls == 1]
        top = [c for c in th_.columns if c.startswith("shap__")]
        ok6 = bool(len(th_) and top and np.isfinite(th_[top].values).all() and (th_[top].abs().sum(axis=1) > 0).all())
        T.append(("TC6", "Explanation available for alerts", f"SHAP contributions present for all {len(th_)} theft alerts", ok6))
        tmp = record_decision({}, 123, "confirmed"); T.append(("TC7", "Confirm / dismiss stored", f"decision readable back: {tmp.get(123, {}).get('status')}", tmp.get(123, {}).get("status") == "confirmed"))
        rep = report_csv(base, tmp); rr = pd.read_csv(io.StringIO(rep))
        T.append(("TC8", "Export alert report", f"CSV with {len(rr)} alert rows and {rr.shape[1]} columns", len(rr) > 0 and {"alert_type", "decision"} <= set(rr.columns)))
        return pd.DataFrame(T, columns=["ID", "Test", "Result", "Pass"])

    tt = run_tests(); tt["Status"] = np.where(tt.Pass, "✅ PASS", "❌ FAIL")
    st.dataframe(tt[["ID", "Test", "Result", "Status"]], hide_index=True, width="stretch")
    st.caption(f"{int(tt.Pass.sum())}/{len(tt)} tests pass (evaluated on the full replay at the F1-optimal policy).")

    if not DEMO:
        st.subheader("Study results (from the notebook)")
        with st.expander("Five-seed repeat (mean ± std)", expanded=True):
            sd = pd.DataFrame(meta["seeds_table"]); sd = sd[sd.policy == "F1-opt"].sort_values("f1_mean", ascending=False)
            sd["F1"] = sd.f1_mean.round(3).astype(str) + " ± " + sd.f1_std.round(3).astype(str)
            sd["PR-AUC"] = sd.pr_auc_mean.round(3).astype(str) + " ± " + sd.pr_auc_std.round(3).astype(str)
            sd["Recall"] = sd.recall_mean.round(3).astype(str) + " ± " + sd.recall_std.round(3).astype(str)
            sd["False alarms / vehicle-week"] = sd.fa_per_vehicle_week_mean.round(3).astype(str) + " ± " + sd.fa_per_vehicle_week_std.round(3).astype(str)
            st.dataframe(sd[["system", "F1", "PR-AUC", "Recall", "False alarms / vehicle-week"]], hide_index=True, width="stretch")
        with st.expander("Hypothesis tests (α = 0.05, Holm-adjusted)"):
            st.dataframe(pd.DataFrame(meta["hypotheses"])[["hypothesis", "comparison", "n_vehicles", "mean_diff", "ci_low", "ci_high", "p_holm", "reject_H0_at_5%"]].round(4), hide_index=True, width="stretch")
        with st.expander("Ablation, sensitivity and robustness"):
            for key, title in [("ablation", "Ablation"), ("sensitivity", "Sensitivity"), ("robustness", "Robustness")]:
                st.markdown(f"**{title}**"); st.dataframe(pd.DataFrame(meta[key]).round(3), hide_index=True, width="stretch")
        with st.expander("What drives theft decisions (global SHAP)"):
            g = pd.Series(meta["shap_global"]).head(12)[::-1]
            fig = go.Figure(go.Bar(x=g.values, y=[nice(i) for i in g.index], orientation="h", marker_color="#c53030")); fig.update_layout(height=380, margin=dict(l=0, t=10), xaxis_title="mean |SHAP| (theft class)")
            st.plotly_chart(fig, width="stretch")
        with st.expander("Simulated scenarios in the replay"):
            st.dataframe(pd.DataFrame(meta["scenario_counts"]), hide_index=True, width="stretch")
    st.info("**Scope.** Proof-of-concept on simulated theft in passenger-car data (Ann Arbor, USA). Replace the replay with a live telematics feed and real tank/refuel records to move towards field validation.")
