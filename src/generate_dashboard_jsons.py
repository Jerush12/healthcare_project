# save as scripts/generate_dashboard_jsons.py and run: python scripts/generate_dashboard_jsons.py
import pandas as pd
from pathlib import Path
import json

ROOT = Path('.')
DATA_CSV = ROOT / 'data' / 'healthcare_dataset.csv'
OUT = ROOT / 'data'
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA_CSV)

# choose how many rows to export for client side (increase if your PC can handle it)
CLIENT_ROWS = 5000   # <-- change this to 10000 if you want more
MODEL_SAMPLE_ROWS = 2000

cols_client = ['Age','Medical Condition','Medication','Test Results','Billing Amount','Date of Admission','Hospital','Insurance Provider','Room Number']
cols_billing = ['Billing Amount','Date of Admission','Hospital','Insurance Provider']
cols_model = ['Test Results','Age','Medical Condition','Medication','Billing Amount']

client_df = df[ [c for c in cols_client if c in df.columns] ].copy().head(CLIENT_ROWS)
billing_df = df[ [c for c in cols_billing if c in df.columns] ].copy()
model_df = df[ [c for c in cols_model if c in df.columns] ].dropna(subset=['Test Results']).head(MODEL_SAMPLE_ROWS)

# ensure dates serializable
if 'Date of Admission' in client_df.columns:
    client_df['Date of Admission'] = pd.to_datetime(client_df['Date of Admission'], errors='coerce').dt.strftime('%Y-%m-%d')
if 'Date of Admission' in billing_df.columns:
    billing_df['Date of Admission'] = pd.to_datetime(billing_df['Date of Admission'], errors='coerce').dt.strftime('%Y-%m-%d')

client_df = client_df.where(pd.notnull(client_df), None)
billing_df = billing_df.where(pd.notnull(billing_df), None)
model_df = model_df.where(pd.notnull(model_df), None)

(client_out := OUT / 'client_data.json').write_text(client_df.to_json(orient='records', date_format='iso'), encoding='utf-8')
(billing_out := OUT / 'billing_rows.json').write_text(billing_df.to_json(orient='records', date_format='iso'), encoding='utf-8')
(model_out := OUT / 'model_sample.json').write_text(model_df.to_json(orient='records', date_format='iso'), encoding='utf-8')

meta = {
    "hospitals": sorted(df['Hospital'].dropna().astype(str).unique().tolist()) if 'Hospital' in df.columns else [],
    "insurers": sorted(df['Insurance Provider'].dropna().astype(str).unique().tolist()) if 'Insurance Provider' in df.columns else [],
    "date_min": str(pd.to_datetime(df['Date of Admission'], errors='coerce').min().date()) if 'Date of Admission' in df.columns else None,
    "date_max": str(pd.to_datetime(df['Date of Admission'], errors='coerce').max().date()) if 'Date of Admission' in df.columns else None
}
(OUT / 'meta_filters.json').write_text(json.dumps(meta), encoding='utf-8')

print('Wrote:')
print(' -', client_out, client_df.shape)
print(' -', billing_out, billing_df.shape)
print(' -', model_out, model_df.shape)
print(' -', OUT / 'meta_filters.json')
