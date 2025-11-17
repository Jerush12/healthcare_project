# src/eda.py
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from utils import load_data, IMG_DIR, render_html, WEB_DIR
import os

plt.rcParams.update({'figure.dpi': 120})

def safe_numeric(series):
    return pd.to_numeric(series, errors='coerce')

def task1_eda():
    df = load_data()

    # Ensure expected columns exist
    for col in ["Age", "Billing Amount", "Room Number", "Medical Condition", "Admission Type", "Medication"]:
        if col not in df.columns:
            raise KeyError(f"Column {col} not found in dataset.")

    # Clean numeric columns
    df["Age"] = safe_numeric(df["Age"]).astype(float)
    df["Billing Amount"] = safe_numeric(df["Billing Amount"]).astype(float)
    df["Room Number"] = safe_numeric(df["Room Number"]).astype(pd.Int64Dtype())

    # --- Age distribution (histogram + KDE-like) ---
    fig1, ax1 = plt.subplots(figsize=(8,4))
    ax1.hist(df["Age"].dropna(), bins=25, edgecolor='k', alpha=0.7)
    ax1.set_title("Age Distribution")
    ax1.set_xlabel("Age")
    ax1.set_ylabel("Count")
    fpath1 = IMG_DIR / "age_hist.png"
    fig1.savefig(fpath1, bbox_inches="tight")
    plt.close(fig1)

    # --- Billing amount: boxplot + violin-like (here: box + strip) ---
    fig2, ax2 = plt.subplots(figsize=(8,4))
    ax2.boxplot(df["Billing Amount"].dropna(), vert=False)
    ax2.set_title("Billing Amount — Boxplot")
    ax2.set_xlabel("Billing Amount")
    fpath2 = IMG_DIR / "billing_box.png"
    fig2.savefig(fpath2, bbox_inches="tight")
    plt.close(fig2)

    # Also a violin-like by plotting a histogram rotated (simple alternative)
    fig2b, ax2b = plt.subplots(figsize=(8,4))
    ax2b.violinplot(df["Billing Amount"].dropna(), vert=False, showmeans=True)
    ax2b.set_title("Billing Amount — Violin")
    ax2b.set_xlabel("Billing Amount")
    fpath2b = IMG_DIR / "billing_violin.png"
    fig2b.savefig(fpath2b, bbox_inches="tight")
    plt.close(fig2b)

    # --- Room number distribution (counts) ---
    room_counts = df["Room Number"].value_counts().head(30)
    fig3, ax3 = plt.subplots(figsize=(10,4))
    room_counts.sort_index().plot(kind='bar', ax=ax3)
    ax3.set_title("Room Number — Top occurrences")
    ax3.set_xlabel("Room Number")
    ax3.set_ylabel("Count")
    fpath3 = IMG_DIR / "room_bar.png"
    fig3.savefig(fpath3, bbox_inches="tight")
    plt.close(fig3)

    # --- Frequencies: Medical Condition, Admission Type, Medication ---
    cond = df["Medical Condition"].fillna("Unknown").value_counts().head(30)
    fig4, ax4 = plt.subplots(figsize=(10,5))
    cond.plot(kind='bar', ax=ax4)
    ax4.set_title("Medical Condition — Frequency (top 30)")
    fpath4 = IMG_DIR / "med_condition_bar.png"
    fig4.savefig(fpath4, bbox_inches="tight")
    plt.close(fig4)

    adm = df["Admission Type"].fillna("Unknown").value_counts().head(30)
    fig5, ax5 = plt.subplots(figsize=(10,4))
    adm.plot(kind='bar', ax=ax5)
    ax5.set_title("Admission Type — Frequency")
    fpath5 = IMG_DIR / "admission_type_bar.png"
    fig5.savefig(fpath5, bbox_inches="tight")
    plt.close(fig5)

    med = df["Medication"].fillna("Unknown").value_counts().head(30)
    fig6, ax6 = plt.subplots(figsize=(10,5))
    med.plot(kind='bar', ax=ax6)
    ax6.set_title("Medication — Frequency (top 30)")
    fpath6 = IMG_DIR / "medication_bar.png"
    fig6.savefig(fpath6, bbox_inches="tight")
    plt.close(fig6)

    # Compose HTML body
    body = f"""
    <section class="card">
      <h2>Age distribution</h2>
      <img src="../outputs/images/age_hist.png" alt="Age distribution" class="visual" />
    </section>

    <section class="card">
      <h2>Billing amount — boxplot and violin</h2>
      <div class="two-grid">
        <img src="../outputs/images/billing_box.png" alt="Billing box" class="visual small" />
        <img src="../outputs/images/billing_violin.png" alt="Billing violin" class="visual small" />
      </div>
    </section>

    <section class="card">
      <h2>Room number occurrences (top)</h2>
      <img src="../outputs/images/room_bar.png" alt="Room numbers" class="visual" />
    </section>

    <section class="card">
      <h2>Frequency — Medical Condition</h2>
      <img src="../outputs/images/med_condition_bar.png" alt="Medical condition" class="visual" />
    </section>

    <section class="card">
      <h2>Frequency — Admission Type</h2>
      <img src="../outputs/images/admission_type_bar.png" alt="Admission type" class="visual" />
    </section>

    <section class="card">
      <h2>Frequency — Medication</h2>
      <img src="../outputs/images/medication_bar.png" alt="Medication" class="visual" />
    </section>
    """

    out_html = WEB_DIR / "task1_eda.html"
    render_html(out_html, "Task 1 — EDA", body)
    print("EDA images saved into outputs/images/ and HTML into web/task1_eda.html")


if __name__ == "__main__":
    task1_eda()
