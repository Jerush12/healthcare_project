# src/modeling_plotly.py
import pandas as pd
import numpy as np
from utils import load_data, render_html, WEB_DIR, save_pickle
from plotly_utils import fig_to_html_div
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
import plotly.express as px
import plotly.graph_objects as go

def prepare_features(df):
    df = df.copy()
    drop_cols = ["Name", "Doctor", "Hospital", "Room Number", "Discharge Date", "Date of Admission"]
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    if "Test Results" not in df.columns:
        raise KeyError("Test Results column missing.")
    y = df["Test Results"]
    X = df.drop(columns=["Test Results"])
    X = X.fillna("Unknown")
    for col in ["Age", "Billing Amount"]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            # simple median fill for numeric
            X[col] = X[col].fillna(X[col].median())
    cat_cols = X.select_dtypes(include=["object","category"]).columns.tolist()
    ohe = None
    if len(cat_cols):
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        X_cat = pd.DataFrame(ohe.fit_transform(X[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X.index)
        X = pd.concat([X.drop(columns=cat_cols), X_cat], axis=1)
    return X, y, ohe

def train_and_evaluate_plotly():
    df = load_data()
    X, y, ohe = prepare_features(df)

    is_regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 10

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if is_regression:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        metrics_html = f"<p>Regression — MSE: {mse:.3f}, R2: {r2:.3f}</p>"
        # Scatter plot predicted vs actual with hover
        df_plot = pd.DataFrame({"Actual": y_test.astype(float).values, "Predicted": preds})
        fig = px.scatter(df_plot, x="Actual", y="Predicted", title="Predicted vs Actual (Regression)", hover_data=df_plot.columns)
        fig.add_shape(type="line", x0=df_plot["Actual"].min(), x1=df_plot["Actual"].max(),
                      y0=df_plot["Actual"].min(), y1=df_plot["Actual"].max(), line=dict(dash='dash'))
        plot_div = fig_to_html_div(fig)
    else:
        # classification
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train.astype(str))
        preds = model.predict(X_test)
        accuracy = accuracy_score(y_test.astype(str), preds)
        report = classification_report(y_test.astype(str), preds)
        metrics_html = f"<p>Classification — Accuracy: {accuracy:.3f}</p><pre>{report}</pre>"

        # Confusion matrix heatmap
        labels = list(np.unique(np.concatenate([y_test.astype(str).unique(), pd.Series(preds).astype(str).unique()])))
        cm = confusion_matrix(y_test.astype(str), preds, labels=labels)
        fig = go.Figure(data=go.Heatmap(z=cm, x=labels, y=labels, colorscale='Viridis'))
        fig.update_layout(title="Confusion Matrix (Actual vs Predicted)", xaxis_title="Predicted", yaxis_title="Actual")
        # add hover template for cells
        plot_div = fig_to_html_div(fig)

        # Also produce predicted vs actual jitter scatter for quick view
        df_scatter = pd.DataFrame({"Actual": y_test.astype(str).values, "Predicted": preds.astype(str)})
        # Map categories to numbers for plotting with jitter
        cat_map = {cat:i for i,cat in enumerate(sorted(set(df_scatter["Actual"]).union(set(df_scatter["Predicted"]))))}
        df_scatter["ActualNum"] = df_scatter["Actual"].map(cat_map) + (np.random.rand(len(df_scatter))-0.5)*0.2
        df_scatter["PredNum"] = df_scatter["Predicted"].map(cat_map) + (np.random.rand(len(df_scatter))-0.5)*0.2
        fig2 = px.scatter(df_scatter, x="ActualNum", y="PredNum", hover_data=["Actual","Predicted"], title="Predicted vs Actual (classification — jittered)")
        fig2.update_xaxes(tickmode='array', tickvals=list(cat_map.values()), ticktext=list(cat_map.keys()))
        fig2.update_yaxes(tickmode='array', tickvals=list(cat_map.values()), ticktext=list(cat_map.keys()))
        plot_div = plot_div + "<hr/>" + fig_to_html_div(fig2)

    # Save model
    save_pickle(model, "model.pkl")

    # Save predictions CSV
    pred_df = pd.DataFrame({"predicted": preds, "actual": y_test.values}, index=X_test.index)
    pred_df.to_csv((WEB_DIR.parent / "outputs" / "artifacts" / "predictions.csv"))

    # Compose HTML
    body = f"""
    <section class="card">
      <h2>Model performance</h2>
      {metrics_html}
    </section>

    <section class="card">
      <h2>Interactive visualizations</h2>
      {plot_div}
    </section>
    """

    out_html = WEB_DIR / "task2_model.html"
    render_html(out_html, "Task 2 — Interactive Modeling (Plotly)", body)
    print("Saved interactive modeling page:", out_html)

if __name__ == "__main__":
    train_and_evaluate_plotly()
