# src/build_dashboard.py
"""
Build a single-page interactive dashboard (Plotly + client-side filters) that embeds
all task visualizations (Task 1..4) into one navigable HTML page: web/dashboard.html

This updated version adds a top navbar with filtering controls:
 - Date range (based on Date of Admission if available)
 - Hospital (unique list)
 - Insurance Provider (unique list)

Filtering is performed client-side in the browser: the script embeds the necessary
raw data as JSON and JavaScript re-renders Plotly charts when controls change.

Usage:
    python src/build_dashboard.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from jinja2 import Template
from plotly_utils import fig_to_html_div
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "healthcare_dataset.csv"
WEB_DIR = ROOT / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)
OUT_HTML = WEB_DIR / "dashboard.html"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please download and place it there.")

# Load data
raw = pd.read_csv(DATA_PATH)

# Normalize column names
raw.columns = [c.strip() for c in raw.columns]

# Parse date column if present
date_col = None
for cand in ['Date of Admission', 'Admission Date', 'Date']:
    if cand in raw.columns:
        date_col = cand
        break

if date_col is not None:
    raw[date_col] = pd.to_datetime(raw[date_col], errors='coerce')

# Fill NA with explicit 'Unknown' for categorical filters
for cat in ['Hospital', 'Insurance Provider']:
    if cat in raw.columns:
        raw[cat] = raw[cat].fillna('Unknown').astype(str)

# Helper: safe numeric
def safe_numeric(s):
    return pd.to_numeric(s, errors='coerce')

# Basic cleaning for numeric fields used in plots
raw['Age_clean'] = safe_numeric(raw.get('Age'))
raw['Billing_clean'] = safe_numeric(raw.get('Billing Amount'))
raw['Room_clean'] = raw.get('Room Number').astype(str)

# Columns to embed in client JSON (keeps page size manageable)
cols_for_client = [c for c in raw.columns if c in [
    'Age', 'Medical Condition', 'Medication', 'Test Results', 'Billing Amount',
    'Date of Admission', 'Hospital', 'Insurance Provider', 'Room Number'
]]
client_df = raw[cols_for_client].copy()
if date_col is not None and 'Date of Admission' in client_df.columns:
    client_df['Date of Admission'] = raw[date_col].dt.strftime('%Y-%m-%d')

client_json = client_df.where(pd.notnull(client_df), None).to_dict(orient='records')

# Filters lists
hospitals = sorted(raw['Hospital'].dropna().astype(str).unique().tolist()) if 'Hospital' in raw.columns else []
insurers = sorted(raw['Insurance Provider'].dropna().astype(str).unique().tolist()) if 'Insurance Provider' in raw.columns else []

date_min = None
date_max = None
if date_col is not None:
    non_null_dates = raw[date_col].dropna()
    if len(non_null_dates):
        date_min = non_null_dates.min().strftime('%Y-%m-%d')
        date_max = non_null_dates.max().strftime('%Y-%m-%d')

# Precompute small aggregates
med_freq = raw['Medical Condition'].fillna('Unknown').value_counts().nlargest(200).reset_index()
med_freq.columns = ['Medical Condition', 'Count']
med_freq_json = med_freq.to_dict(orient='records')

adm_freq = raw['Admission Type'].fillna('Unknown').value_counts().reset_index()
adm_freq.columns = ['Admission Type', 'Count']
adm_freq_json = adm_freq.to_dict(orient='records')

meds_freq = raw['Medication'].fillna('Unknown').value_counts().nlargest(200).reset_index()
meds_freq.columns = ['Medication', 'Count']
meds_freq_json = meds_freq.to_dict(orient='records')

room_counts = raw['Room Number'].fillna('Unknown').astype(str).value_counts().nlargest(200).reset_index()
room_counts.columns = ['Room Number', 'Count']
room_counts_json = room_counts.to_dict(orient='records')

# Modeling sample: small client-side sample of rows containing Test Results
model_rows = []
if 'Test Results' in raw.columns:
    sample = raw[['Test Results', 'Age', 'Medical Condition', 'Medication', 'Billing Amount']].dropna(subset=['Test Results']).head(500)
    model_rows = sample.where(pd.notnull(sample), None).to_dict(orient='records')

# Billing rows for anomalies
billing_rows = raw[['Billing Amount', 'Date of Admission', 'Hospital', 'Insurance Provider']].copy()
if 'Date of Admission' in billing_rows.columns:
    billing_rows['Date of Admission'] = pd.to_datetime(billing_rows['Date of Admission'], errors='coerce').dt.strftime('%Y-%m-%d')
billing_rows = billing_rows.where(pd.notnull(billing_rows), None).to_dict(orient='records')

# Template: embeds JSON into the page and defines client-side JS to:
# - populate filter controls
# - re-render Plotly charts when filters change
html_template = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Healthcare Dashboard — Tasks 1-4 (filters)</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    :root{--bg:#071129;--card:#0f172a;--muted:#9fb0d6;--accent:#4fd1c5}
    body{margin:0;font-family:Inter,system-ui,Segoe UI,Helvetica,Arial;background:linear-gradient(135deg,var(--bg) 0%, #041029 100%);color:#e6eef8}
    .topbar{display:flex;gap:12px;align-items:center;padding:12px 18px;background:linear-gradient(180deg,rgba(255,255,255,0.02),rgba(255,255,255,0.01));box-shadow:0 8px 30px rgba(0,0,0,0.5)}
    .wrap{display:flex;min-height:calc(100vh - 68px)}
    .sidebar{width:260px;padding:20px}
    .content{flex:1;padding:22px}
    .nav button{display:block;width:100%;padding:10px 12px;margin-bottom:8px;border-radius:8px;border:none;background:transparent;color:var(--muted);text-align:left;cursor:pointer}
    .nav button.active{background:linear-gradient(90deg, rgba(79,209,197,0.12), rgba(79,209,197,0.04));color:#dff6f3}
    .card{background:linear-gradient(180deg,rgba(255,255,255,0.02),rgba(255,255,255,0.01));border-radius:12px;padding:16px;margin-bottom:18px}
    .controls{display:flex;gap:12px;align-items:center}
    label{font-size:13px;color:var(--muted);}
    select,input[type=date]{background:transparent;color:#e6eef8;padding:8px;border-radius:8px;border:1px solid rgba(255,255,255,0.04)}
    .section{display:none}
    .section.active{display:block}
    @media (max-width:900px){.wrap{flex-direction:column}.sidebar{width:100%}}
  </style>
</head>
<body>
  <div class="topbar">
    <div style="font-weight:700;font-size:18px">Healthcare Dashboard</div>
    <div style="flex:1"></div>
    <div class="controls">
      <label>From: <input type="date" id="date_from" /></label>
      <label>To: <input type="date" id="date_to" /></label>
      <label>Hospital:
        <select id="filter_hospital"><option value="__ALL__">All</option></select>
      </label>
      <label>Insurer:
        <select id="filter_insurer"><option value="__ALL__">All</option></select>
      </label>
      <button id="apply_filters">Apply</button>
      <button id="reset_filters">Reset</button>
    </div>
  </div>

  <div class="wrap">
    <aside class="sidebar">
      <div style="font-size:16px;font-weight:700;margin-bottom:8px">Tasks</div>
      <div class="nav">
        <button class="nav-btn active" data-target="task1">Task 1 — EDA</button>
        <button class="nav-btn" data-target="task2">Task 2 — Modeling</button>
        <button class="nav-btn" data-target="task3">Task 3 — Anomalies</button>
        <button class="nav-btn" data-target="task4">Task 4 — AI Recommendation</button>
      </div>
    </aside>

    <main class="content">
      <section id="task1" class="section active">
        <div class="card"><h3>Age distribution</h3><div id="plot_age"></div></div>
        <div class="card"><h3>Billing — violin + box</h3><div id="plot_billing"></div></div>
        <div class="card"><h3>Room counts</h3><div id="plot_rooms"></div></div>
        <div class="card"><h3>Medical Condition — top</h3><div id="plot_conditions"></div></div>
        <div class="card"><h3>Admission Type</h3><div id="plot_admission"></div></div>
        <div class="card"><h3>Medication — top</h3><div id="plot_medication"></div></div>
      </section>

      <section id="task2" class="section">
        <div class="card"><h3>Modeling — sample predicted vs actual (client-side sample)</h3><div id="plot_model"></div></div>
      </section>

      <section id="task3" class="section">
        <div class="card"><h3>Anomalies — billing scatter</h3><div id="plot_anom_scatter"></div></div>
        <div class="card"><h3>Anomalies — billing distribution</h3><div id="plot_anom_hist"></div></div>
      </section>

      <section id="task4" class="section">
        <div class="card"><h3>AI Recommendation (sample)</h3>
          <div id="ai_sample"></div>
        </div>
      </section>
    </main>
  </div>

<script>
// Embedded data from server-side (safe JSON)
const CLIENT_DATA = {{ client_json | safe }};
const MED_FREQ = {{ med_freq_json | safe }};
const ADM_FREQ = {{ adm_freq_json | safe }};
const MEDS_FREQ = {{ meds_freq_json | safe }};
const ROOM_COUNTS = {{ room_counts_json | safe }};
const MODEL_SAMPLE = {{ model_rows | safe }};
const BILLING_ROWS = {{ billing_rows | safe }};

// Filters initial values (from server)
const HOSPITALS = {{ hospitals | safe }};
const INSURERS = {{ insurers | safe }};
const DATE_MIN = {{ date_min | tojson }};
const DATE_MAX = {{ date_max | tojson }};

// Utility: parse date safely
function parseDate(s){ if(!s) return null; let d = new Date(s); return isNaN(d)?null:d; }

// Initialize filter controls
function initFilters(){
  const hospSel = document.getElementById('filter_hospital');
  HOSPITALS.forEach(h => { let opt = document.createElement('option'); opt.value = h; opt.text = h; hospSel.appendChild(opt); });
  const insSel = document.getElementById('filter_insurer');
  INSURERS.forEach(i => { let opt = document.createElement('option'); opt.value = i; opt.text = i; insSel.appendChild(opt); });
  if(DATE_MIN){ document.getElementById('date_from').value = DATE_MIN; }
  if(DATE_MAX){ document.getElementById('date_to').value = DATE_MAX; }
}

// Apply filters to client data and return filtered array
function applyFiltersToData(){
  const from = document.getElementById('date_from').value;
  const to = document.getElementById('date_to').value;
  const hosp = document.getElementById('filter_hospital').value;
  const ins = document.getElementById('filter_insurer').value;
  const f_from = from ? new Date(from) : null;
  const f_to = to ? new Date(to) : null;

  return CLIENT_DATA.filter(r => {
    const dateKey = 'Date of Admission';
    if(r[dateKey]){
      const rd = new Date(r[dateKey]);
      if(f_from && rd < f_from) return false;
      if(f_to && rd > f_to) return false;
    }
    if(hosp !== '__ALL__' && r['Hospital'] && r['Hospital'] !== hosp) return false;
    if(ins !== '__ALL__' && r['Insurance Provider'] && r['Insurance Provider'] !== ins) return false;
    return true;
  });
}

// Render functions for each plot using Plotly
function renderAgePlot(data){
  const ages = data.map(d => d['Age']).filter(x => x!=null).map(Number);
  const trace = { x: ages, type: 'histogram', nbinsx: 30 };
  const layout = { title: 'Age distribution' };
  Plotly.react('plot_age', [trace], layout, {responsive:true});
}

function renderBillingPlot(data){
  const vals = data.map(d => d['Billing Amount']).filter(x => x!=null).map(Number);
  const trace = { type: 'violin', x: vals, box: { visible: true }, meanline: { visible: true } };
  const layout = { title: 'Billing Amount — Violin + Box' };
  Plotly.react('plot_billing', [trace], layout, {responsive:true});
}

function renderRoomsPlot(data){
  const counts = {};
  data.forEach(r => { const k = r['Room Number'] || 'Unknown'; counts[k] = (counts[k]||0)+1; });
  const items = Object.entries(counts).sort((a,b)=>b[1]-a[1]).slice(0,50);
  const x = items.map(i=>i[0]); const y = items.map(i=>i[1]);
  const trace = { x:x, y:y, type:'bar' };
  const layout = { title: 'Room Number — Top occurrences', xaxis:{tickangle:-45} };
  Plotly.react('plot_rooms', [trace], layout, {responsive:true});
}

function renderConditionsPlot(data){
  const counts = {};
  data.forEach(r => { const k = r['Medical Condition'] || 'Unknown'; counts[k] = (counts[k]||0)+1; });
  const items = Object.entries(counts).sort((a,b)=>b[1]-a[1]).slice(0,40);
  const x = items.map(i=>i[0]); const y = items.map(i=>i[1]);
  Plotly.react('plot_conditions', [{x:x,y:y,type:'bar'}], {title:'Medical Condition — top'}, {responsive:true});
}

function renderAdmissionPlot(data){
  const counts = {};
  data.forEach(r => { const k = r['Admission Type'] || 'Unknown'; counts[k] = (counts[k]||0)+1; });
  const items = Object.entries(counts).sort((a,b)=>b[1]-a[1]);
  const x = items.map(i=>i[0]); const y = items.map(i=>i[1]);
  Plotly.react('plot_admission', [{x:x,y:y,type:'bar'}], {title:'Admission Type — frequency'}, {responsive:true});
}

function renderMedicationPlot(data){
  const counts = {};
  data.forEach(r => { const k = r['Medication'] || 'Unknown'; counts[k] = (counts[k]||0)+1; });
  const items = Object.entries(counts).sort((a,b)=>b[1]-a[1]).slice(0,40);
  const x = items.map(i=>i[0]); const y = items.map(i=>i[1]);
  Plotly.react('plot_medication', [{x:x,y:y,type:'bar'}], {title:'Medication — top'}, {responsive:true});
}

// Modeling plot (client-side sample)
function renderModelPlot(){
  const actual = MODEL_SAMPLE.map(r=>r['Test Results']);
  const idx = actual.map((v,i)=>i);
  const trace = { x: idx, y: actual, mode:'markers', type:'scatter', marker:{size:8} };
  Plotly.react('plot_model',[trace],{title:'Sample Test Results (raw values)'} ,{responsive:true});
}

// Anomalies plots using billing rows
function computeAnomalies(billingRows){
  const vals = billingRows.map((r,i)=>{return {i:i,val: r['Billing Amount']!=null?Number(r['Billing Amount']):null, raw:r};}).filter(x=>x.val!=null);
  const numbers = vals.map(v=>v.val);
  if(numbers.length==0){ return {anomalyIdx:[], vals:vals}; }
  const mean = numbers.reduce((a,b)=>a+b,0)/numbers.length;
  const sd = Math.sqrt(numbers.map(x=>Math.pow(x-mean,2)).reduce((a,b)=>a+b,0)/numbers.length);
  const zThresh = 3.0;
  const an_z = vals.filter(v=>Math.abs((v.val-mean)/sd) > zThresh).map(v=>v.i);
  const sorted = [...vals].sort((a,b)=>a.val-b.val);
  const k = Math.max(1, Math.floor(sorted.length*0.01));
  const an_iso = new Set();
  for(let j=0;j<k;j++){ an_iso.add(sorted[j].i); an_iso.add(sorted[sorted.length-1-j].i); }
  const union = Array.from(new Set([...an_z,...Array.from(an_iso)]) );
  return {anomalyIdx:union, vals:vals};
}

function renderAnomalyPlots(filteredBilling){
  const res = computeAnomalies(filteredBilling);
  const xs = filteredBilling.map((r,i)=>i);
  const ys = filteredBilling.map(r=> r['Billing Amount']!=null?Number(r['Billing Amount']):null);
  const colors = xs.map(i => res.anomalyIdx.includes(i) ? 'red' : 'blue');
  const trace = { x: xs, y: ys, mode:'markers', marker:{color:colors, size:8}, type:'scatter' };
  Plotly.react('plot_anom_scatter',[trace],{title:'Billing Amounts — anomalies highlighted'},{responsive:true});

  const hist = [{ x: ys.filter(x=>x!=null), type:'histogram', nbinsx:50 }];
  const layout = { title: 'Billing distribution' };
  Plotly.react('plot_anom_hist', hist, layout, {responsive:true});
}

// Render AI sample card
function renderAISample(){
  const sample = CLIENT_DATA.find(r => r['Age']!=null) || {};
  const rec = `As a clinician I note the predicted test result: ${sample['Test Results'] || 'Abnormal'}. Given age ${sample['Age']||'N/A'} and condition ${sample['Medical Condition']||'N/A'}, consider a follow-up test and medication review.`;
  document.getElementById('ai_sample').innerText = rec;
}

// Main render pipeline
function renderAll(){
  const filtered = applyFiltersToData();
  renderAgePlot(filtered);
  renderBillingPlot(filtered);
  renderRoomsPlot(filtered);
  renderConditionsPlot(filtered);
  renderAdmissionPlot(filtered);
  renderMedicationPlot(filtered);
  renderModelPlot();
  const billingFiltered = BILLING_ROWS.filter(r => {
    const hosp = document.getElementById('filter_hospital').value;
    const ins = document.getElementById('filter_insurer').value;
    if(hosp !== '__ALL__' && r['Hospital'] && r['Hospital'] !== hosp) return false;
    if(ins !== '__ALL__' && r['Insurance Provider'] && r['Insurance Provider'] !== ins) return false;
    const from = document.getElementById('date_from').value;
    const to = document.getElementById('date_to').value;
    if(from && r['Date of Admission']){ if(new Date(r['Date of Admission']) < new Date(from)) return false; }
    if(to && r['Date of Admission']){ if(new Date(r['Date of Admission']) > new Date(to)) return false; }
    return true;
  });
  renderAnomalyPlots(billingFiltered);
  renderAISample();
}

// Sidebar navigation
function initNav(){
  const buttons = document.querySelectorAll('.nav-btn');
  buttons.forEach(btn => btn.addEventListener('click', ()=>{
    document.querySelectorAll('.nav-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    const target = btn.dataset.target;
    document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
    document.getElementById(target).classList.add('active');
  }));
}

// Hook buttons
document.addEventListener('DOMContentLoaded', ()=>{
  initFilters();
  initNav();
  document.getElementById('apply_filters').addEventListener('click', ()=>{ renderAll(); });
  document.getElementById('reset_filters').addEventListener('click', ()=>{ document.getElementById('filter_hospital').value='__ALL__'; document.getElementById('filter_insurer').value='__ALL__'; if(DATE_MIN) document.getElementById('date_from').value=DATE_MIN; if(DATE_MAX) document.getElementById('date_to').value=DATE_MAX; renderAll(); });
  renderAll();
});
</script>
</body>
</html>
"""

# Render template with embedded JSON strings
template = Template(html_template)
rendered = template.render(
    client_json=json.dumps(client_json),
    med_freq_json=json.dumps(med_freq_json),
    adm_freq_json=json.dumps(adm_freq_json),
    meds_freq_json=json.dumps(meds_freq_json),
    room_counts_json=json.dumps(room_counts_json),
    model_rows=json.dumps(model_rows),
    billing_rows=json.dumps(billing_rows),
    hospitals=json.dumps(hospitals),
    insurers=json.dumps(insurers),
    date_min=date_min if date_min is not None else 'null',
    date_max=date_max if date_max is not None else 'null'
)

OUT_HTML.write_text(rendered, encoding='utf-8')
print(f"Dashboard with client-side filters written to: {OUT_HTML}")
print("Open it in your browser to explore the interactive dashboard with filters.")
