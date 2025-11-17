# src/modeling.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
from utils import load_data, IMG_DIR, ART_DIR, render_html, save_pickle, WEB_DIR
import os

plt.rcParams.update({'figure.dpi': 120})

def prepare_features(df):
    df = df.copy()
    # drop name, doctor, hospital, room number unique ids — but could keep some categorical
    drop_cols = ["Name", "Doctor", "Hospital", "Room Number", "Discharge Date", "Date of Admission"]
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    # Target
    if "Test Results" not in df.columns:
        raise KeyError("Test Results column missing.")
    y = df["Test Results"]
    X = df.drop(columns=["Test Results"])

    # Fill simple missing values
    X = X.fillna("Unknown")
    # Numeric conversions
    for col in ["Age", "Billing Amount"]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(X[col].median() if X[col].dtype != object else 0)
    # One-hot encode categorical columns
    cat_cols = X.select_dtypes(include=["object","category"]).columns.tolist()
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    if len(cat_cols):
        ohe_fit = ohe.fit(X[cat_cols])
        X_cat = pd.DataFrame(ohe.transform(X[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X.index)
        X = pd.concat([X.drop(columns=cat_cols), X_cat], axis=1)
    else:
        ohe_fit = None
    return X, y, ohe_fit

def train_and_evaluate():
    df = load_data()
    X, y, ohe = prepare_features(df)

    # If y is numeric with many unique values -> regression, else classification
    is_regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 10

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if is_regression:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        metrics_html = f"<p>Regression — MSE: {mse:.3f}, R2: {r2:.3f}</p>"
    else:
        # classification: encode y if needed
        y_train_enc = y_train.astype(str)
        y_test_enc = y_test.astype(str)
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train_enc)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test_enc, preds)
        report = classification_report(y_test_enc, preds)
        cm = confusion_matrix(y_test_enc, preds)
        metrics_html = f"<p>Classification — Accuracy: {acc:.3f}</p><pre>{report}</pre>"

        # confusion matrix plot
        fig, ax = plt.subplots(figsize=(6,5))
        cax = ax.matshow(cm, cmap='viridis')
        fig.colorbar(cax)
        ax.set_title("Confusion matrix (test)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ticks = range(len(np.unique(y_test_enc)))
        labels = np.unique(y_test_enc)
        ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=45)
        ax.set_yticks(ticks); ax.set_yticklabels(labels)
        plt.tight_layout()
        figpath = IMG_DIR / "confusion_matrix.png"
        fig.savefig(figpath, bbox_inches="tight")
        plt.close(fig)

    # Save model and predictions
    save_pickle(model, "model.pkl")
    # Save predictions CSV (concise)
    preds_df = pd.DataFrame({
        "index": X_test.index,
        "predicted": preds,
        "actual": y_test.values
    }).set_index("index")
    preds_df.to_csv(ART_DIR / "predictions.csv")
    print("Saved model and predictions.")

    # Predicted vs actual plot
    fig2, ax2 = plt.subplots(figsize=(8,5))
    if is_regression:
        ax2.scatter(y_test, preds, alpha=0.6)
        ax2.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title("Predicted vs Actual (regression)")
    else:
        # For classification: plot top categories pairs with jitter
        import random
        actual = y_test.astype(str)
        pred = pd.Series(preds).astype(str).values
        mapping = {v:i for i,v in enumerate(sorted(set(actual.tolist() + list(pred))))}
        y_act = [mapping[a] + (random.random()-0.5)*0.2 for a in actual]
        y_pred = [mapping[p] + (random.random()-0.5)*0.2 for p in pred]
        ax2.scatter(y_act, y_pred, alpha=0.6)
        ax2.set_xticks(list(mapping.values()))
        ax2.set_xticklabels(list(mapping.keys()), rotation=45)
        ax2.set_yticks(list(mapping.values()))
        ax2.set_yticklabels(list(mapping.keys()), rotation=45)
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title("Predicted vs Actual (classification — jittered indices)")

    figpath2 = IMG_DIR / "pred_vs_actual.png"
    fig2.savefig(figpath2, bbox_inches="tight")
    plt.close(fig2)

    # Compose HTML
    body = f"""
    <section class="card">
      <h2>Model performance</h2>
      {metrics_html}
    </section>

    <section class="card">
      <h2>Predicted vs Actual</h2>
      <img src="../outputs/images/pred_vs_actual.png" alt="Pred vs actual" class="visual" />
    </section>
    """
    out_html = WEB_DIR / "task2_model.html"
    render_html(out_html, "Task 2 — Supervised Learning (Test Results)", body)
    print("Model page at web/task2_model.html")


if __name__ == "__main__":
    train_and_evaluate()
