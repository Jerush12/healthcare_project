# src/anomaly_full.py
"""
Task 3 — Anomaly detection on Billing Amounts:
- Uses z-score and IsolationForest
- Flags union of anomalies
- Saves anomalies CSV and an interactive HTML report (Plotly)
"""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from utils import load_data, render_html, ART_DIR, WEB_DIR
import plotly.express as px
import plotly.graph_objects as go

OUT_ART = ART_DIR
OUT_ART.mkdir(parents=True, exist_ok=True)

def detect_anomalies():
    df = load_data()
    if "Billing Amount" not in df.columns:
        raise KeyError("Column 'Billing Amount' not found.")
    ba = pd.to_numeric(df["Billing Amount"], errors='coerce')
    s = ba.dropna()
    if s.empty:
        raise ValueError("No valid Billing Amount values to analyze.")

    # Z-score
    z = np.abs(stats.zscore(s))
    z_thresh = 3.0
    anomalies_z = s.index[z > z_thresh].tolist()

    # IsolationForest
    iso = IsolationForest(contamination=0.01, random_state=42)
    iso.fit(s.values.reshape(-1,1))
    isopred = iso.predict(s.values.reshape(-1,1))  # -1 = anomaly
    anomalies_iso = s.index[isopred == -1].tolist()

    anomalies = sorted(set(anomalies_z).union(set(anomalies_iso)))

    # Save CSV of anomalies (index + billing + some context columns if present)
    cols_to_save = ["Billing Amount"]
    for c in ["Name","Medical Condition","Date of Admission","Hospital","Insurance Provider","Medication"]:
        if c in df.columns:
            cols_to_save.append(c)
    save_df = df.loc[anomalies, cols_to_save].copy()
    save_df.to_csv(OUT_ART / "anomalies_task3.csv", index=True)

    # Prepare plots
    # scatter highlight anomalies
    plot_df = pd.DataFrame({
        "record_index": range(len(s)),
        "original_index": s.index,
        "Billing Amount": s.values,
        "is_anomaly": [1 if idx in anomalies else 0 for idx in s.index]
    })
    fig_scatter = px.scatter(plot_df, x="record_index", y="Billing Amount", color="is_anomaly",
                             color_continuous_scale=["blue","red"], title="Billing Amounts — anomalies highlighted",
                             hover_data=["original_index","Billing Amount"])
    scatter_html = fig_scatter.to_html(full_html=False, include_plotlyjs='cdn')

    # histogram with anomaly overlay
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=s.values, nbinsx=60, name="Billing Amount histogram", opacity=0.9))
    if anomalies:
        fig_hist.add_trace(go.Scatter(x=s.loc[anomalies].values, y=[0.5]*len(anomalies),
                                      mode='markers', marker=dict(color='red', size=8),
                                      name='Anomalies'))
    fig_hist.update_layout(title="Billing Amount distribution with anomalies overlay")
    hist_html = fig_hist.to_html(full_html=False, include_plotlyjs='cdn')

    # Interpretation (simple)
    top5 = s.loc[anomalies].sort_values(ascending=False).head(5)
    interpretation = "<ul>"
    for idx, val in top5.items():
        interpretation += f"<li>Record {int(idx)} — Billing: {val:.2f} — possible rare expensive case or billing error.</li>"
    interpretation += "</ul>"

    # Write HTML
    body = f"""
    <section class='card'>
      <h2>Anomaly Detection — Billing Amount</h2>
      <p>Methods used: z-score (threshold=3.0) and IsolationForest (1% contamination). Union of both methods flagged anomalies for review.</p>
      <p>Number of anomalies detected: <strong>{len(anomalies)}</strong></p>
    </section>

    <section class='card'>
      <h2>Top suspicious entries</h2>
      {interpretation}
    </section>

    <section class='card'>
      <h2>Scatter — anomalies highlighted</h2>
      {scatter_html}
    </section>

    <section class='card'>
      <h2>Distribution + anomaly overlay</h2>
      {hist_html}
    </section>
    """
    out_html = WEB_DIR / "task3_anomalies.html"
    render_html(out_html, "Task 3 — Billing Anomalies", body)
    print("Anomaly detection done. Results saved to:", OUT_ART / "anomalies_task3.csv")
    print("Interactive report:", out_html)

if __name__ == "__main__":
    detect_anomalies()
