# src/utils.py
import pandas as pd
import numpy as np
import os
from pathlib import Path
from jinja2 import Template
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "healthcare_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
IMG_DIR = OUTPUT_DIR / "images"
ART_DIR = OUTPUT_DIR / "artifacts"
WEB_DIR = ROOT / "web"
CSS_DIR = WEB_DIR / "css"

for p in (OUTPUT_DIR, IMG_DIR, ART_DIR, WEB_DIR, CSS_DIR):
    os.makedirs(p, exist_ok=True)

def load_data(path=None):
    p = DATA_PATH if path is None else Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at {p}. Please download from Kaggle and place it there.")
    df = pd.read_csv(p)
    return df

def save_pickle(obj, fname):
    joblib.dump(obj, ART_DIR / fname)

def load_pickle(fname):
    return joblib.load(ART_DIR / fname)

def render_html(output_path, title, body_html, css_path="css/styles.css"):
    """
    Renders a page using a minimal template. `body_html` may contain raw HTML (e.g. Plotly divs).
    """
    template = """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{title}}</title>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <link rel="stylesheet" href="{{css}}">
    </head>
    <body>
      <header class="site-header">
        <h1>{{title}}</h1>
        <p class="subtitle">Interactive Plotly report</p>
      </header>
      <main class="content">
        {{body_html | safe}}
      </main>
      <footer class="site-footer">
        <p>healthcare analysis • generated</p>
      </footer>
    </body>
    </html>
    """
    t = Template(template)
    html = t.render(title=title, body_html=body_html, css=css_path)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved HTML -> {output_path}")
