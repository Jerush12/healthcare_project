# src/modeling_full.py
"""
Task 2 — Supervised Learning (full, robust):
- Loads data from data/healthcare_dataset.csv using utils.load_data()
- Prepares features to predict Test Results
- Auto-detects classification vs regression target
- Splits train/test, trains RandomForest, evaluates with appropriate metrics
- Saves model and predictions to outputs/artifacts/
- Writes interactive HTML report web/task2_model.html (Plotly)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
import plotly.express as px
import plotly.graph_objects as go

# utils is expected to be in src/utils.py from earlier deliverable
from utils import load_data, render_html, ART_DIR, WEB_DIR, save_pickle

ROOT = Path(__file__).resolve().parents[1]
OUT_ART = ART_DIR
OUT_ART.mkdir(parents=True, exist_ok=True)

def safe_numeric(s):
    return pd.to_numeric(s, errors='coerce')

def prepare_features(df):
    """
    Prepare X, y for modeling.
    - drops identifying columns (optional)
    - coerces numeric columns
    - fills missing values
    - one-hot encodes categorical columns (backwards compatible)
    Returns: X (DataFrame), y (Series), ohe (OneHotEncoder or None)
    """
    df = df.copy()

    # Drop obvious identity / high-cardinality columns (customize if needed)
    to_drop = [c for c in ["Name", "Doctor", "Hospital", "Room Number", "Discharge Date", "Date of Admission"] if c in df.columns]
    if len(to_drop) > 0:
        df = df.drop(columns=to_drop)

    if "Test Results" not in df.columns:
        raise KeyError("Column 'Test Results' not found in dataset.")

    y = df["Test Results"].copy()
    X = df.drop(columns=["Test Results"]).copy()

    # Fill missing categorical values
    X = X.fillna("Unknown")

    # Numeric conversions and simple imputation
    for c in ["Age", "Billing Amount"]:
        if c in X.columns:
            X[c] = safe_numeric(X[c])
            # fill numeric NaNs with median
            median_val = X[c].median()
            if np.isnan(median_val):
                median_val = 0.0
            X[c] = X[c].fillna(median_val)

    # Convert datetime columns to string (avoid issues with OHE)
    for c in X.select_dtypes(include=["datetime", "datetimetz"]).columns:
        X[c] = X[c].astype(str)

    # One-hot encode categorical columns (backwards-compatible constructor and feature name retrieval)
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    ohe = None
    if len(cat_cols) > 0:
        # Create OneHotEncoder compatibly for sklearn versions
        try:
            # sklearn >=1.2 uses sparse_output
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            # older sklearn uses 'sparse' arg
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

        X_cat_arr = ohe.fit_transform(X[cat_cols])

        # Retrieve feature names (compatibly)
        try:
            feature_names = ohe.get_feature_names_out(cat_cols)
        except AttributeError:
            # older sklearn may have get_feature_names
            try:
                feature_names = ohe.get_feature_names(cat_cols)
            except Exception:
                # fallback to generic names
                feature_names = [f"{c}_{i}" for c in cat_cols for i in range(X_cat_arr.shape[1] // max(1, len(cat_cols)))]

        X_cat = pd.DataFrame(X_cat_arr, columns=feature_names, index=X.index)
        X = pd.concat([X.drop(columns=cat_cols), X_cat], axis=1)

    return X, y, ohe

def train_and_evaluate():
    """Main pipeline: load, prepare, train, evaluate, save, and write HTML report."""
    print("Loading data...")
    df = load_data()

    print("Preparing features...")
    X, y, ohe = prepare_features(df)

    # Decide between regression and classification:
    is_regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 10
    print(f"Detected task type: {'Regression' if is_regression else 'Classification'}")

    # For classification, keep y as strings (some labels may already be strings)
    if is_regression:
        y_processed = pd.to_numeric(y, errors="coerce")
    else:
        # Cast to string to avoid weird dtype issues (and to preserve class names)
        y_processed = y.astype(str)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_processed, test_size=0.20, random_state=42
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Train model
    if is_regression:
        model = RandomForestRegressor(n_estimators=200, random_state=42)
        print("Training RandomForestRegressor...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        metrics_html = f"<p><strong>Regression</strong> — MSE: {mse:.3f}, R²: {r2:.3f}</p>"

        # Plot predicted vs actual (scatter + identity line)
        df_plot = pd.DataFrame({"Actual": y_test.astype(float).values, "Predicted": preds})
        fig = px.scatter(df_plot, x="Actual", y="Predicted", title="Predicted vs Actual (Regression)", hover_data=df_plot.columns)
        fig.add_shape(type="line",
                      x0=df_plot["Actual"].min(), y0=df_plot["Actual"].min(),
                      x1=df_plot["Actual"].max(), y1=df_plot["Actual"].max(),
                      line=dict(color="red", dash="dash"))
        plot_div = fig.to_html(full_html=False, include_plotlyjs='cdn')
    else:
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        print("Training RandomForestClassifier...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test.astype(str), preds.astype(str))
        report = classification_report(y_test.astype(str), preds.astype(str))
        cm = confusion_matrix(y_test.astype(str), preds.astype(str))
        metrics_html = f"<p><strong>Classification</strong> — Accuracy: {acc:.3f}</p><pre>{report}</pre>"

        # Confusion matrix heatmap
        labels = list(np.unique(np.concatenate([y_test.astype(str).unique(), pd.Series(preds).astype(str).unique()])))
        fig_cm = go.Figure(data=go.Heatmap(z=cm, x=labels, y=labels, colorscale='Viridis'))
        fig_cm.update_layout(title="Confusion Matrix (Actual vs Predicted)", xaxis_title="Predicted", yaxis_title="Actual")
        cm_html = fig_cm.to_html(full_html=False, include_plotlyjs='cdn')

        # Pred vs actual scatter (categorical jitter)
        df_scatter = pd.DataFrame({"Actual": y_test.astype(str).values, "Predicted": pd.Series(preds).astype(str).values})
        cats = sorted(list(set(df_scatter["Actual"].tolist() + df_scatter["Predicted"].tolist())))
        mapper = {c: i for i, c in enumerate(cats)}
        df_scatter["ActualNum"] = df_scatter["Actual"].map(mapper) + (np.random.rand(len(df_scatter)) - 0.5) * 0.25
        df_scatter["PredNum"] = df_scatter["Predicted"].map(mapper) + (np.random.rand(len(df_scatter)) - 0.5) * 0.25
        fig_scatter = px.scatter(df_scatter, x="ActualNum", y="PredNum", hover_data=["Actual", "Predicted"], title="Predicted vs Actual (classification — jittered)")
        fig_scatter.update_xaxes(tickmode='array', tickvals=list(mapper.values()), ticktext=list(mapper.keys()))
        fig_scatter.update_yaxes(tickmode='array', tickvals=list(mapper.values()), ticktext=list(mapper.keys()))
        scatter_html = fig_scatter.to_html(full_html=False, include_plotlyjs='cdn')

        plot_div = cm_html + "<hr/>" + scatter_html

    # Save model & predictions
    print("Saving model and predictions...")
    save_pickle(model, "model_task2.pkl")
    preds_df = pd.DataFrame({"predicted": preds, "actual": y_test.values}, index=X_test.index)
    preds_df.to_csv(OUT_ART / "predictions_task2.csv", index=True)

    # Write HTML report
    print("Rendering HTML report...")
    body = f"""
    <section class='card'>
      <h2>Model evaluation</h2>
      {metrics_html}
    </section>
    <section class='card'>
      <h2>Predicted vs Actual</h2>
      {plot_div}
    </section>
    """
    out_html = WEB_DIR / "task2_model.html"
    render_html(out_html, "Task 2 — Supervised Learning", body)

    print("Task 2 completed.")
    print(f"Model saved to: outputs/artifacts/model_task2.pkl")
    print(f"Predictions saved to: outputs/artifacts/predictions_task2.csv")
    print(f"Report written to: {out_html}")

if __name__ == "__main__":
    train_and_evaluate()
