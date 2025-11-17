# src/anomaly_plotly.py
import pandas as pd
import numpy as np
from utils import load_data, render_html, WEB_DIR
from plotly_utils import fig_to_html_div
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.ensemble import IsolationForest

def detect_anomalies_plotly():
    df = load_data()
    if "Billing Amount" not in df.columns:
        raise KeyError("Billing Amount column missing.")
    ba = pd.to_numeric(df["Billing Amount"], errors="coerce")
    s = ba.dropna()
    s_idx = s.index

    # Z-score method
    z = np.abs(stats.zscore(s))
    z_thresh = 3.0
    anomalies_z = s.index[z > z_thresh]

    # IsolationForest
    iso = IsolationForest(contamination=0.01, random_state=42)
    X = s.values.reshape(-1,1)
    iso.fit(X)
    iso_pred = iso.predict(X)  # -1 anomaly
    anomalies_iso = s.index[iso_pred == -1]

    anom_union = sorted(set(anomalies_z).union(set(anomalies_iso)))
    anom_mask = s.index.isin(anom_union)

    # Dataframe for plotting with hover info
    plot_df = pd.DataFrame({
        "record_index": list(range(len(s))),
        "original_index": s.index,
        "Billing Amount": s.values,
        "is_anomaly": anom_mask.astype(int)
    })

    # Scatter with anomalies highlighted
    fig_scatter = px.scatter(plot_df, x="record_index", y="Billing Amount", color="is_anomaly",
                             color_continuous_scale=["blue","red"], title="Billing Amounts — anomalies highlighted",
                             hover_data=["original_index","Billing Amount"])
    scatter_div = fig_to_html_div(fig_scatter)

    # Histogram density + anomaly overlay
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=s.values, nbinsx=60, name="Billing Amount histogram", opacity=0.9))
    if len(anom_union) > 0:
        fig_hist.add_trace(go.Scatter(x=s.loc[anom_union].values, y=[0.5]*len(anom_union),
                                      mode='markers', marker=dict(color='red', size=9),
                                      name='Anomalies (red)'))
    fig_hist.update_layout(title="Billing Amount distribution with anomalies overlay", bargap=0.1)
    hist_div = fig_to_html_div(fig_hist)

    # Top anomalies list (descending)
    top = s.loc[anom_union].sort_values(ascending=False).head(10)
    list_html = "<ul>"
    for idx_val, amt in top.items():
        list_html += f"<li>Record {int(idx_val)} — Billing amount: {amt:.2f}</li>"
    list_html += "</ul>"

    # Save list to artifacts CSV
    out_csv_path = WEB_DIR.parent / "outputs" / "artifacts" / "anomalies_plotly.csv"
    pd.DataFrame({"index": anom_union, "Billing Amount": s.loc[anom_union].values}).to_csv(out_csv_path, index=False)

    body = f"""
    <section class="card">
      <h2>Anomaly Detection — Billing Amount</h2>
      <p>Methods: Z-score (threshold 3.0) &amp; IsolationForest (1% contamination). Combined flags shown below.</p>
      <p>Number detected: <strong>{len(anom_union)}</strong></p>
    </section>

    <section class="card">
      <h2>Top suspicious entries</h2>
      {list_html}
    </section>

    <section class="card">
      <h2>Interactive scatter (anomalies highlighted)</h2>
      {scatter_div}
    </section>

    <section class="card">
      <h2>Distribution + anomaly overlay</h2>
      {hist_div}
    </section>
    """

    out_html = WEB_DIR / "task3_anomalies.html"
    render_html(out_html, "Task 3 — Interactive Anomalies (Plotly)", body)
    print("Saved interactive anomalies page:", out_html)

if __name__ == "__main__":
    detect_anomalies_plotly()
