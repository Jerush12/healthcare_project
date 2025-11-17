# src/anomaly.py
import pandas as pd
import numpy as np
from utils import load_data, IMG_DIR, WEB_DIR, render_html, save_pickle
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from scipy import stats

plt.rcParams.update({'figure.dpi': 120})

def detect_anomalies():
    df = load_data()
    if "Billing Amount" not in df.columns:
        raise KeyError("Billing Amount column missing.")
    ba = pd.to_numeric(df["Billing Amount"], errors="coerce")
    idx = ba.dropna().index
    s = ba.loc[idx]

    # Method 1: Z-score
    z = np.abs(stats.zscore(s))
    z_thresh = 3.0
    anomalies_z = s.index[z > z_thresh]

    # Method 2: IsolationForest
    iso = IsolationForest(contamination=0.01, random_state=42)
    X = s.values.reshape(-1,1)
    iso.fit(X)
    preds = iso.predict(X)  # -1 anomaly, 1 normal
    anomalies_iso = s.index[preds == -1]

    # Combine anomalies
    anom_union = sorted(set(anomalies_z).union(set(anomalies_iso)))
    anom_df = pd.DataFrame({
        "index": anom_union,
        "Billing Amount": s.loc[anom_union].values
    }).set_index("index")

    # Save anomalies list
    anom_df.to_csv('../outputs/artifacts/anomalies.csv')

    # Plot: Billing amount vs index highlight anomalies
    fig, ax = plt.subplots(figsize=(10,4))
    ax.scatter(range(len(s)), s.values, alpha=0.5, label="Billing")
    anom_positions = [list(s.index).index(i) for i in anom_union]
    ax.scatter(anom_positions, s.loc[anom_union].values, color='red', label="Anomaly", s=50)
    ax.set_title("Billing Amounts — anomalies highlighted")
    ax.set_xlabel("Record index (non-null Billing Amount)")
    ax.set_ylabel("Billing Amount")
    ax.legend()
    figpath = IMG_DIR / "anomaly_scatter.png"
    fig.savefig(figpath, bbox_inches="tight")
    plt.close(fig)

    # Simple interpretation (top 5)
    top5 = s.loc[anom_union].sort_values(ascending=False).head(5)
    interpretation = "<ul>"
    for idx_val, amt in top5.items():
        interpretation += f"<li>Record {idx_val}: Billing amount {amt:.2f} — may be a rare expensive case or billing data error.</li>"
    interpretation += "</ul>"

    body = f"""
    <section class="card">
      <h2>Anomaly Detection — Billing Amount</h2>
      <p>Methods used: z-score (threshold 3.0) and IsolationForest (1% contamination). Union of results flagged as anomalies for review.</p>
      <p>Number of anomalies detected: <strong>{len(anom_union)}</strong></p>
    </section>

    <section class="card">
      <h2>Top suspicious billing entries</h2>
      {interpretation}
    </section>

    <section class="card">
      <h2>Visualization</h2>
      <img src="../outputs/images/anomaly_scatter.png" alt="Anomalies" class="visual" />
    </section>
    """
    out_html = WEB_DIR / "task3_anomalies.html"
    render_html(out_html, "Task 3 — Billing Anomalies", body)
    print("Anomaly page at web/task3_anomalies.html and anomalies CSV saved.")

if __name__ == "__main__":
    detect_anomalies()
