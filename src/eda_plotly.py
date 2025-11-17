# src/eda_plotly.py
import pandas as pd
import numpy as np
from utils import load_data, WEB_DIR, render_html
from plotly_utils import fig_to_html_div
import plotly.express as px
import plotly.graph_objects as go

def safe_numeric(series):
    return pd.to_numeric(series, errors='coerce')

def task1_eda_plotly():
    df = load_data()

    # Ensure expected columns exist
    for col in ["Age", "Billing Amount", "Room Number", "Medical Condition", "Admission Type", "Medication"]:
        if col not in df.columns:
            raise KeyError(f"Column {col} not found in dataset.")

    # Clean numeric columns
    df["Age"] = safe_numeric(df["Age"]).astype(float)
    df["Billing Amount"] = safe_numeric(df["Billing Amount"]).astype(float)
    # Room number keep as string for categorical counts if not numeric
    df["Room Number"] = df["Room Number"].astype(str).fillna("Unknown")

    # Age distribution - histogram + KDE-like rug
    fig_age = px.histogram(df, x="Age", nbins=30, title="Age distribution", marginal="box", template="plotly_white")
    age_div = fig_to_html_div(fig_age)

    # Billing amount - violin + box combined
    fig_bill = go.Figure()
    fig_bill.add_trace(go.Violin(x=df["Billing Amount"].dropna(), side='positive', name='Billing Violin', box_visible=True))
    fig_bill.update_layout(title="Billing Amount — Violin + Box")
    billing_div = fig_to_html_div(fig_bill)

    # Room number top occurrences (bar)
    top_rooms = df["Room Number"].value_counts().nlargest(30).reset_index()
    top_rooms.columns = ["Room Number", "Count"]
    fig_rooms = px.bar(top_rooms, x="Room Number", y="Count", title="Room Number — Top occurrences")
    room_div = fig_to_html_div(fig_rooms)

    # Medical Condition frequency (top 30)
    cond = df["Medical Condition"].fillna("Unknown").value_counts().nlargest(30).reset_index()
    cond.columns = ["Medical Condition", "Count"]
    fig_cond = px.bar(cond, x="Medical Condition", y="Count", title="Medical Condition — Frequency (top 30)")
    cond_div = fig_to_html_div(fig_cond)

    # Admission Type frequency
    adm = df["Admission Type"].fillna("Unknown").value_counts().reset_index()
    adm.columns = ["Admission Type", "Count"]
    fig_adm = px.bar(adm, x="Admission Type", y="Count", title="Admission Type — Frequency")
    adm_div = fig_to_html_div(fig_adm)

    # Medication frequency (top 30)
    med = df["Medication"].fillna("Unknown").value_counts().nlargest(30).reset_index()
    med.columns = ["Medication", "Count"]
    fig_med = px.bar(med, x="Medication", y="Count", title="Medication — Frequency (top 30)")
    med_div = fig_to_html_div(fig_med)

    # Compose body (embed divs)
    body = f"""
    <section class="card">
      <h2>Age distribution</h2>
      {age_div}
    </section>

    <section class="card">
      <h2>Billing amount — violin + box</h2>
      {billing_div}
    </section>

    <section class="card">
      <h2>Room number occurrences (top)</h2>
      {room_div}
    </section>

    <section class="card">
      <h2>Medical Condition — Frequency (top 30)</h2>
      {cond_div}
    </section>

    <section class="card">
      <h2>Admission Type — Frequency</h2>
      {adm_div}
    </section>

    <section class="card">
      <h2>Medication — Frequency (top 30)</h2>
      {med_div}
    </section>
    """

    out_html = WEB_DIR / "task1_eda.html"
    render_html(out_html, "Task 1 — Interactive EDA (Plotly)", body)
    print("Saved interactive EDA page:", out_html)

if __name__ == "__main__":
    task1_eda_plotly()
